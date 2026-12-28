// Dynamic provider discovery, queue-group serialization, refresh re-wrapping, and stale-ctx
// hot-reload resilience for pi-llm-queue.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { addressModel, queuedProviders } from "../src/addressing.js";

interface RegisteredEntry {
	name: string;
	baseUrl?: string;
	api?: string;
	apiKey?: string;
	authHeader?: boolean;
	models?: Array<{ id: string; name?: string; api?: string; provider?: string; baseUrl?: string }>;
	streamSimple?: (...args: unknown[]) => unknown;
}

function startStub(): Promise<{ port: number; hits: Array<{ url: string; headers: Record<string, string | string[] | undefined> }>; close: () => void }> {
	const hits: Array<{ url: string; headers: Record<string, string | string[] | undefined> }> = [];
	const server = createServer((req, res) => {
		req.resume();
		req.on("end", () => {
			hits.push({ url: req.url ?? "", headers: req.headers as Record<string, string> });
			if ((req.url ?? "").endsWith("/chat/completions")) {
				res.writeHead(200, { "content-type": "text/event-stream" });
				res.write(`data: ${JSON.stringify({ id: "1", object: "chat.completion.chunk", choices: [{ index: 0, delta: { content: "ok" }, finish_reason: null }] })}\n\n`);
				res.end("data: [DONE]\n\n");
			} else {
				res.writeHead(200, { "content-type": "application/json" });
				res.end(JSON.stringify({ released: true, bytes: 0 }));
			}
		});
	});
	return new Promise((resolve) =>
		server.listen(0, "127.0.0.1", () =>
			resolve({
				port: (server.address() as { port: number }).port,
				hits,
				close: () => server.close(),
			}),
		),
	);
}

let importCount = 0;

function createMockRegistry(initial: Record<string, RegisteredEntry>, nativeIds: string[] = []) {
	const extProviders = new Map<string, RegisteredEntry>(Object.entries(initial));
	const unregistered: string[] = [];
	const registerCalls: Array<{ name: string; config: Partial<RegisteredEntry> }> = [];
	const builtInCloudModels = [
		{ id: "gemini-flash-latest", name: "Gemini Flash", api: "google-generative-ai", provider: "google", baseUrl: "https://generativelanguage.googleapis.com" },
	];

	const registerProvider = (name: string, config: Partial<RegisteredEntry>) => {
		registerCalls.push({ name, config });
		const prev = extProviders.get(name) ?? { name };
		const next: RegisteredEntry = { ...prev };
		for (const [k, v] of Object.entries(config)) {
			if (v !== undefined) (next as unknown as Record<string, unknown>)[k] = v;
		}
		extProviders.set(name, next);
	};

	const unregisterProvider = (name: string) => {
		unregistered.push(name);
		extProviders.delete(name);
	};

	const modelRegistry = {
		getRegisteredNativeProvider: (name: string) => (nativeIds.includes(name) ? { id: name } : undefined),
		getRegisteredProviderIds: () => [...new Set([...extProviders.keys(), ...nativeIds])],
		getRegisteredProviderConfig: (name: string) => extProviders.get(name),
		getProvider: (name: string) => {
			const e = extProviders.get(name);
			return e ? { id: name, name: e.name, baseUrl: e.baseUrl } : undefined;
		},
		getAll: () => {
			const out: Array<Record<string, unknown>> = [...builtInCloudModels];
			for (const [id, entry] of extProviders) {
				for (const m of entry.models ?? []) {
					out.push({ ...m, provider: id, api: m.api ?? entry.api, baseUrl: m.baseUrl ?? entry.baseUrl });
				}
			}
			return out;
		},
	};

	return { extProviders, unregistered, registerCalls, registerProvider, unregisterProvider, modelRegistry };
}

async function loadWithDynamicRegistry(
	queueConfig: Record<string, unknown>,
	dynamicProviders: Record<string, RegisteredEntry>,
	nativeIds: string[] = [],
	role?: string,
) {
	const dir = mkdtempSync(join(tmpdir(), "pi-llm-queue-dyn-"));
	const configPath = join(dir, "llm-queue.json");
	writeFileSync(configPath, JSON.stringify(queueConfig));
	// Intentionally empty static models.json: all local providers come dynamically from modelRegistry.
	writeFileSync(join(dir, "models.json"), JSON.stringify({ providers: {} }));

	process.env.PI_CODING_AGENT_DIR = dir;
	process.env.OPENAI_API_KEY = "test";
	if (role === undefined) delete process.env.PI_QUEUE_ROLE;
	else process.env.PI_QUEUE_ROLE = role;

	const url = new URL(`../src/extension.ts?dyn=${importCount++}`, import.meta.url).href;
	const extension = (await import(url)).default as (pi: unknown) => void;

	const handlers = new Map<string, (...args: unknown[]) => unknown>();
	const mock = createMockRegistry(dynamicProviders, nativeIds);
	extension({
		on: (event: string, fn: (...args: unknown[]) => unknown) => handlers.set(event, fn),
		registerCommand: () => {},
		registerProvider: mock.registerProvider,
		unregisterProvider: mock.unregisterProvider,
	});

	const notifications: Array<{ msg: string; level: string }> = [];
	const ctx = {
		sessionManager: { getSessionId: () => "dyn-sess-1" },
		ui: {
			setStatus: () => {},
			notify: (msg: string, level: string) => notifications.push({ msg, level }),
		},
		modelRegistry: mock.modelRegistry,
	};

	return {
		dir,
		configPath,
		handlers,
		notifications,
		ctx,
		mock,
		cleanup: () => {
			try {
				handlers.get("session_shutdown")?.({}, ctx);
			} catch {}
			try {
				rmSync(dir, { recursive: true, force: true });
			} catch {}
		},
	};
}

test("dynamic provider discovery wraps llama-swap/strata/local into one shared group queue with empty models.json", async (t) => {
	const stub = await startStub();
	t.after(() => stub.close());
	const url8888 = `http://127.0.0.1:${stub.port}/v1`;
	const url8080 = "http://127.0.0.1:8080/v1";

	const queues = {
		"local-gpu": {
			enabled: true,
			match: ["llama-swap", "strata", "local", url8888, url8080],
		},
	};
	const dynamicProviders: Record<string, RegisteredEntry> = {
		"llama-swap": {
			name: "Llama Swap",
			baseUrl: url8888,
			api: "openai-completions",
			apiKey: "nussdhome",
			authHeader: true,
			models: [
				{ id: "nemochonk-gsq-rco-iq3_s", name: "NemoChonk" },
				{ id: "qwen4-35b-a3b", name: "Qwen4" },
			],
		},
		strata: {
			name: "Strata",
			baseUrl: url8888,
			api: "openai-completions",
			models: [{ id: "qwen4-35b-a3b" }],
		},
		local: {
			name: "Local",
			baseUrl: url8080,
			api: "openai-completions",
			models: [{ id: "local-test" }],
		},
	};

	const h = await loadWithDynamicRegistry(
		{ schemaVersion: 1, defaults: {}, queues, cacheRelease: { enabled: true, roles: ["child"], timeoutMs: 500 } },
		dynamicProviders,
		["native-llama"],
		"child",
	);
	t.after(h.cleanup);

	await h.handlers.get("session_start")!({ type: "session_start", reason: "startup" }, h.ctx);

	// All three dynamic providers are wrapped, while built-in google and native-llama are untouched.
	for (const id of ["llama-swap", "strata", "local"]) {
		const cfg = h.mock.extProviders.get(id);
		assert.equal(typeof cfg?.streamSimple, "function", `expected ${id} to be wrapped`);
		assert.equal(cfg?.api, "openai-completions");
		// Existing provider fields from pi-llama-swap must be preserved by merge semantics.
		if (id === "llama-swap") {
			assert.equal(cfg?.baseUrl, url8888);
			assert.equal(cfg?.apiKey, "nussdhome");
			assert.equal(cfg?.authHeader, true);
			assert.equal(cfg?.models?.length, 2);
		}
	}
	assert.equal(h.mock.extProviders.has("google"), false, "built-in cloud provider must not be wrapped");
	assert.equal(h.mock.extProviders.has("native-llama"), false, "native extension provider must not be wrapped");
	assert.equal(
		h.notifications.some((n) => n.msg.includes("names no provider")),
		false,
		`unexpected unmatched-key warning: ${JSON.stringify(h.notifications)}`,
	);

	// Verify addressing resolves all dynamic selectors to the single shared "local-gpu" queue.
	const catalog = {
		"llama-swap": { baseUrl: url8888 },
		strata: { baseUrl: url8888 },
		local: { baseUrl: url8080 },
	};
	assert.deepEqual(queuedProviders(queues, catalog).sort(), ["llama-swap", "local", "strata"]);
	assert.equal(addressModel({ provider: "llama-swap", baseUrl: url8888 }, queues, catalog).queueKey, "local-gpu");
	assert.equal(addressModel({ provider: "strata", baseUrl: url8888 }, queues, catalog).queueKey, "local-gpu");
	assert.equal(addressModel({ provider: "local", baseUrl: url8080 }, queues, catalog).queueKey, "local-gpu");

	// Stream through the wrapped llama-swap provider and confirm cache-release header flows through.
	const streamFn = h.mock.extProviders.get("llama-swap")!.streamSimple!;
	const stream = streamFn(
		{
			id: "nemochonk-gsq-rco-iq3_s",
			name: "NemoChonk",
			api: "openai-completions",
			provider: "llama-swap",
			baseUrl: url8888,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			reasoning: false,
			contextWindow: 8192,
			maxTokens: 1024,
		},
		{ messages: [{ role: "user", content: "hi", timestamp: Date.now() }] },
		{ sessionId: "dyn-sess-1", apiKey: "test" },
	) as AsyncIterable<unknown>;
	for await (const _event of stream) void _event;
	const hit = stub.hits.find((x) => x.url.endsWith("/chat/completions"));
	assert.ok(hit, "wrapped llama-swap stream did not reach stub server");
	assert.equal(hit.headers["x-strata-conversation-key"], "dyn-sess-1");
	h.handlers.get("session_shutdown")?.({}, h.ctx);
	await new Promise((r) => setTimeout(r, 150));
	assert.ok(stub.hits.find((x) => x.url === "/v1/conversation/release"), "cache release should hit /v1/conversation/release");
});

test("empty dynamic provider (initial discovery failed) still gets wrapped and re-wraps after refresh wipe", async (t) => {
	const url8888 = "http://127.0.0.1:8888/v1";
	const h = await loadWithDynamicRegistry(
		{
			schemaVersion: 1,
			queues: {
				"local-gpu": { enabled: true, match: ["llama-swap", url8888] },
			},
		},
		{
			"llama-swap": {
				name: "Llama Swap",
				baseUrl: url8888,
				api: "openai-completions",
				models: [],
			},
		},
	);
	t.after(h.cleanup);

	await h.handlers.get("session_start")!({ type: "session_start", reason: "startup" }, h.ctx);
	const firstWrap = h.mock.extProviders.get("llama-swap")?.streamSimple;
	assert.equal(typeof firstWrap, "function", "dynamic provider with empty models[] must still be wrapped");

	// Simulate pi-llama-swap refreshProvider(): unregisterProvider + registerProvider wipes streamSimple.
	h.mock.unregisterProvider("llama-swap");
	h.mock.registerProvider("llama-swap", {
		name: "Llama Swap",
		baseUrl: url8888,
		api: "openai-completions",
		models: [{ id: "nemochonk-gsq-rco-iq3_s" }],
	});
	assert.equal(h.mock.extProviders.get("llama-swap")?.streamSimple, undefined);

	// Next model_select or agent_start silently re-attaches queuedStream without wiping models.
	await h.handlers.get("model_select")!({}, h.ctx);
	assert.equal(h.mock.extProviders.get("llama-swap")?.streamSimple, firstWrap);
	assert.equal(h.mock.extProviders.get("llama-swap")?.models?.length, 1);
});

test("hot-reload disabling a dynamic group does not unregister llama-swap and passes through unqueued", async (t) => {
	const stub = await startStub();
	t.after(() => stub.close());
	const url8888 = `http://127.0.0.1:${stub.port}/v1`;
	const h = await loadWithDynamicRegistry(
		{
			schemaVersion: 1,
			queues: {
				"local-gpu": { enabled: true, match: ["llama-swap", url8888] },
			},
			cacheRelease: { enabled: true, roles: ["child"], timeoutMs: 500 },
		},
		{
			"llama-swap": {
				name: "Llama Swap",
				baseUrl: url8888,
				api: "openai-completions",
				models: [{ id: "nemochonk-gsq-rco-iq3_s" }],
			},
		},
		[],
		"child",
	);
	t.after(h.cleanup);

	await h.handlers.get("session_start")!({ type: "session_start", reason: "startup" }, h.ctx);
	assert.equal(typeof h.mock.extProviders.get("llama-swap")?.streamSimple, "function");

	// Disable local-gpu via config edit; wait for debounced watchConfig callback (250ms).
	writeFileSync(
		h.configPath,
		JSON.stringify({
			schemaVersion: 1,
			queues: { "local-gpu": { enabled: false, match: ["llama-swap", url8888] } },
			cacheRelease: { enabled: true, roles: ["child"], timeoutMs: 500 },
		}),
	);
	await new Promise((r) => setTimeout(r, 450));

	assert.equal(h.mock.unregistered.includes("llama-swap"), false, "dynamic provider must NOT be unregistered on reload");
	assert.equal(h.mock.extProviders.get("llama-swap")?.models?.length, 1, "llama-swap models must stay intact");

	// Stream should pass through unqueued and untagged.
	const stream = h.mock.extProviders.get("llama-swap")!.streamSimple!(
		{
			id: "nemochonk-gsq-rco-iq3_s",
			name: "NemoChonk",
			api: "openai-completions",
			provider: "llama-swap",
			baseUrl: url8888,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			reasoning: false,
			contextWindow: 8192,
			maxTokens: 1024,
		},
		{ messages: [{ role: "user", content: "hi", timestamp: Date.now() }] },
		{ sessionId: "dyn-sess-1", apiKey: "test" },
	) as AsyncIterable<unknown>;
	for await (const _event of stream) void _event;
	const hit = stub.hits.find((x) => x.url.endsWith("/chat/completions"));
	assert.ok(hit, "passthrough stream did not reach stub server");
	assert.equal(hit.headers["x-strata-conversation-key"], undefined, "disabled group must pass through untagged");
	h.handlers.get("session_shutdown")?.({}, h.ctx);
});

test("watchConfig survives stale ctx after session replacement and adopts new activeCtx", async (t) => {
	const url8888 = "http://127.0.0.1:8888/v1";
	const h = await loadWithDynamicRegistry(
		{
			schemaVersion: 1,
			queues: {
				"local-gpu": { enabled: true, match: ["llama-swap", url8888] },
			},
		},
		{
			"llama-swap": {
				name: "Llama Swap",
				baseUrl: url8888,
				api: "openai-completions",
				models: [{ id: "nemochonk-gsq-rco-iq3_s" }],
			},
		},
	);
	t.after(h.cleanup);

	const staleErr = new Error("This extension ctx is stale after session replacement or reload.");
	let isStale = false;
	const staleCtx = {
		sessionManager: { getSessionId: () => "stale-sess" },
		get ui() {
			if (isStale) throw staleErr;
			return h.ctx.ui;
		},
		get modelRegistry() {
			if (isStale) throw staleErr;
			return h.ctx.modelRegistry;
		},
	};

	await h.handlers.get("session_start")!({ type: "session_start", reason: "startup" }, staleCtx);
	isStale = true;

	const uncaught: unknown[] = [];
	const onUncaught = (err: unknown) => uncaught.push(err);
	process.on("uncaughtException", onUncaught);
	t.after(() => process.off("uncaughtException", onUncaught));

	// Trigger hot-reload while the captured initial ctx is stale: must NOT throw.
	writeFileSync(
		h.configPath,
		JSON.stringify({
			schemaVersion: 1,
			queues: { "local-gpu": { enabled: true, maxStreams: 1, match: ["llama-swap", url8888] } },
		}),
	);
	await new Promise((r) => setTimeout(r, 450));
	assert.equal(uncaught.length, 0, `stale ctx threw uncaughtException: ${String(uncaught[0])}`);

	// Now simulate a new live session_start updating activeCtx; reload notifications land on the NEW ctx.
	const newNotifications: Array<{ msg: string; level: string }> = [];
	const liveCtx = {
		sessionManager: { getSessionId: () => "live-sess-2" },
		ui: {
			setStatus: () => {},
			notify: (msg: string, level: string) => newNotifications.push({ msg, level }),
		},
		modelRegistry: h.mock.modelRegistry,
	};
	await h.handlers.get("session_start")!({ type: "session_start", reason: "new" }, liveCtx);

	writeFileSync(
		h.configPath,
		JSON.stringify({
			schemaVersion: 1,
			queues: { "local-gpu": { enabled: true, maxStreams: 1, match: ["llama-swap", url8888] } },
		}),
	);
	await new Promise((r) => setTimeout(r, 450));
	assert.equal(uncaught.length, 0);
	assert.ok(
		newNotifications.some((n) => n.msg.includes("config reloaded")),
		`expected reload notify on new liveCtx, got: ${JSON.stringify(newNotifications)}`,
	);
});
