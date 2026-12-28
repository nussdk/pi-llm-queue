// Cache-release contract (the `cacheRelease` config block): a session whose role is in
// cacheRelease.roles tags every provider request with the header cacheRelease.headerName:
// sessionId, and the session_shutdown event POSTs { key: sessionId } to cacheRelease.endpoint
// on every queue base URL that session actually used — fire-and-forget, never blocking.
// Sessions of other roles (parents, the default) are untouched, and the block is off by
// default. Runs against a stub HTTP server (the inference-server stand-in) and a stubbed pi
// ExtensionAPI; the queue daemon may autostart but the assertions do not depend on it
// (the lease client fails open).
import { test } from "node:test";
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { validateConfig } from "../src/config.js";

interface Hit {
	url: string;
	headers: Record<string, string | string[] | undefined>;
	body: string;
}

interface Stub {
	hits: Hit[];
	port: number;
	close(): void;
}

function startStub(): Promise<Stub> {
	const hits: Hit[] = [];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (chunk) => (body += chunk));
		req.on("end", () => {
			hits.push({ url: req.url ?? "", headers: req.headers as Record<string, string>, body });
			if ((req.url ?? "").endsWith("/chat/completions")) {
				// Minimal OpenAI-compatible SSE reply; the provider may still emit an error
				// event on odd chunks — the request has been made either way.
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
				hits,
				port: (server.address() as { port: number }).port,
				close: () => server.close(),
			}),
		),
	);
}

async function waitFor<T>(fn: () => T | undefined, ms: number): Promise<T | undefined> {
	const start = Date.now();
	for (;;) {
		const value = fn();
		if (value !== undefined) return value;
		if (Date.now() - start >= ms) return undefined;
		await new Promise((resolve) => setTimeout(resolve, 50));
	}
}

let importCount = 0;

/** Boot the extension against a stub server + temp agent dir; returns the wired stubs. */
async function loadExtension(role: string | undefined, cacheRelease: Record<string, unknown> | undefined) {
	const stub = await startStub();
	const baseUrl = `http://127.0.0.1:${stub.port}`;
	const dir = mkdtempSync(join(tmpdir(), "pi-llm-queue-test-"));
	writeFileSync(
		join(dir, "llm-queue.json"),
		JSON.stringify({
			schemaVersion: 1,
			defaults: {},
			queues: { [baseUrl]: { maxStreams: 1 } },
			...(cacheRelease ? { cacheRelease } : {}),
		}),
	);
	writeFileSync(
		join(dir, "models.json"),
		JSON.stringify({ providers: { strata: { baseUrl, api: "openai-completions", models: [{ id: "test-model" }] } } }),
	);
	process.env.PI_CODING_AGENT_DIR = dir;
	process.env.OPENAI_API_KEY = "test";
	if (role === undefined) delete process.env.PI_QUEUE_ROLE;
	else process.env.PI_QUEUE_ROLE = role;

	// A cache-busting query per load: module-level constants (config path, role) bind at import.
	const url = new URL(`../src/extension.ts?v=${importCount++}`, import.meta.url).href;
	const extension = (await import(url)).default as (pi: unknown) => void;

	const handlers = new Map<string, (...args: unknown[]) => unknown>();
	const providers = new Map<string, { api: string; streamSimple: (...args: unknown[]) => unknown }>();
	extension({
		on: (event: string, fn: (...args: unknown[]) => unknown) => handlers.set(event, fn),
		registerCommand: () => {},
		registerProvider: (name: string, reg: { api: string; streamSimple: (...args: unknown[]) => unknown }) => providers.set(name, reg),
		unregisterProvider: () => {},
	});

	const ctx = {
		sessionManager: { getSessionId: () => "sess-1" },
		ui: { setStatus: () => {}, notify: () => {} },
		modelRegistry: { getRegisteredNativeProvider: () => undefined },
	};
	await handlers.get("session_start")!({}, ctx);

	return {
		stub,
		providers,
		handlers,
		ctx,
		baseUrl,
		model: {
			id: "test-model",
			name: "test-model",
			api: "openai-completions",
			provider: "strata",
			baseUrl,
			input: ["text"],
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			reasoning: false,
			contextWindow: 8192,
			maxTokens: 1024,
		},
		cleanup: () => {
			stub.close();
			try {
				rmSync(dir, { recursive: true, force: true });
			} catch {}
		},
	};
}

const userContext = { messages: [{ role: "user", content: "hi", timestamp: 0 }] };

async function streamOne(h: Awaited<ReturnType<typeof loadExtension>>) {
	const reg = h.providers.get("strata");
	assert.ok(reg, "strata provider was not registered");
	const stream = reg.streamSimple(h.model, userContext, { sessionId: "sess-1", apiKey: "test" }) as AsyncIterable<unknown>;
	// Drain to the end: the request completes (or errors) and the stream terminates either way.
	for await (const _event of stream) void _event;
}

const chatHit = (hits: Hit[]): Hit | undefined => hits.find((hit) => hit.url.endsWith("/chat/completions"));
const releaseHit = (hits: Hit[]): Hit | undefined => hits.find((hit) => hit.url === "/v1/conversation/release");

test("child session: request carries the conversation-key header, shutdown releases the parked cache", async (t) => {
	const h = await loadExtension("child", { enabled: true, roles: ["child"], timeoutMs: 500 });
	t.after(h.cleanup);
	await streamOne(h);

	const chat = chatHit(h.stub.hits);
	assert.ok(chat, "no chat/completions request reached the stub");
	assert.equal(chat.headers["x-strata-conversation-key"], "sess-1", "conversation-key header missing");

	h.handlers.get("session_shutdown")!({}, h.ctx);
	const released = await waitFor(() => releaseHit(h.stub.hits), 3000);
	assert.ok(released, "no POST /v1/conversation/release reached the stub after session_shutdown");
	assert.equal(released.headers["content-type"], "application/json");
	assert.deepEqual(JSON.parse(released.body), { key: "sess-1" });
});

test("parent session: no header on requests, no release on shutdown", async (t) => {
	const h = await loadExtension("parent", { enabled: true, roles: ["child"], timeoutMs: 500 });
	t.after(h.cleanup);
	await streamOne(h);

	const chat = chatHit(h.stub.hits);
	assert.ok(chat, "no chat/completions request reached the stub");
	assert.equal(chat.headers["x-strata-conversation-key"], undefined, "parent must not be tagged");

	h.handlers.get("session_shutdown")!({}, h.ctx);
	await new Promise((resolve) => setTimeout(resolve, 300));
	assert.equal(releaseHit(h.stub.hits), undefined, "parent shutdown must not release any parked cache");
});

test("pi-better-subagents env markers alone classify a session as child", async (t) => {
	// No PI_QUEUE_ROLE; only the env vars pi-better-subagents' spawnDetached always sets.
	process.env.PI_SUBAGENT_STEER_FILE = "/tmp/steer-file";
	const h = await loadExtension(undefined, { enabled: true, roles: ["child"], timeoutMs: 500 });
	t.after(() => { delete process.env.PI_SUBAGENT_STEER_FILE; return h.cleanup(); });
	await streamOne(h);

	const chat = chatHit(h.stub.hits);
	assert.ok(chat, "no chat/completions request reached the stub");
	assert.equal(chat.headers["x-strata-conversation-key"], "sess-1", "steer-file marker must classify as child");

	h.handlers.get("session_shutdown")!({}, h.ctx);
	const released = await waitFor(() => releaseHit(h.stub.hits), 3000);
	assert.ok(released, "child-by-marker shutdown must release the parked cache");
});

test("cacheRelease absent: tagging stays off by default even for children", async (t) => {
	const h = await loadExtension("child", undefined);
	t.after(h.cleanup);
	await streamOne(h);

	const chat = chatHit(h.stub.hits);
	assert.ok(chat, "no chat/completions request reached the stub");
	assert.equal(chat.headers["x-strata-conversation-key"], undefined, "block absent: no tagging");

	h.handlers.get("session_shutdown")!({}, h.ctx);
	await new Promise((resolve) => setTimeout(resolve, 300));
	assert.equal(releaseHit(h.stub.hits), undefined, "block absent: no release");
});

test("config schema accepts and validates the cacheRelease block", () => {
	// Backwards compatibility: no cacheRelease is still valid.
	assert.deepEqual(validateConfig({ schemaVersion: 1, queues: {} }), []);
	assert.deepEqual(
		validateConfig({
			cacheRelease: { enabled: true, roles: ["child"], endpoint: "/v1/conversation/release", headerName: "X-Strata-Conversation-Key", timeoutMs: 2000 },
		}),
		[],
	);
	const unknown = validateConfig({ cacheRelease: { colur: "red" } });
	assert.equal(unknown.length, 1);
	assert.match(unknown[0], /cacheRelease\.colur is an unknown field/);
	assert.match(unknown[0], /enabled, roles, endpoint, headerName, timeoutMs/);
	assert.match(validateConfig({ cacheRelease: 5 })[0], /cacheRelease must be an object/);
	assert.match(validateConfig({ cacheRelease: { enabled: "yes" } })[0], /cacheRelease\.enabled must be true or false/);
	assert.match(validateConfig({ cacheRelease: { roles: "child" } })[0], /cacheRelease\.roles must be an array of strings/);
	assert.match(validateConfig({ cacheRelease: { endpoint: "" } })[0], /cacheRelease\.endpoint must be a non-empty string/);
	assert.match(validateConfig({ cacheRelease: { timeoutMs: 0 } })[0], /cacheRelease\.timeoutMs must be a number >= 1/);
	// The block is top-level: it is not a queue-entry or defaults field.
	assert.match(validateConfig({ queues: { q: { enabled: true, cacheRelease: {} } } })[0], /queues\.q\.cacheRelease is an unknown field/);
	assert.match(validateConfig({ defaults: { cacheRelease: {} } })[0], /defaults\.cacheRelease is an unknown field/);
	// An unknown top-level field still reports the widened known list.
	assert.match(validateConfig({ nope: 1 })[0], /known: schemaVersion, defaults, queues, cacheRelease/);
});