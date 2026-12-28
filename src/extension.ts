// pi-llm-queue extension: wraps configured providers so a session holds the endpoint's slot for
// its whole run, keeping the KV cache warm for one session at a time.
import { existsSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { createAssistantMessageEventStream, getApiProvider, openAICompletionsApi } from "@earendil-works/pi-ai/compat";
import type {
	Api,
	AssistantMessageEventStream,
	Model,
	SimpleStreamOptions,
	TranscriptContext,
} from "@earendil-works/pi-ai/compat";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { LeaseClient, type Role, type StatusSession } from "./lease-client.ts";
import { loadValidConfig, DEFAULTS, resolveQueuePolicy } from "./config.js";
import { periodForTerms, termsFor } from "./lease-terms.js";
import { watchConfigFile } from "./config-watch.js";
import { ensureStarterConfig } from "./starter-config.ts";
import { addressEndpoint, addressModel, matchingProviders, membersOf, queuedProviders, readProviders } from "./addressing.js";
import { RunLifecycle, SessionRegistry, type Clock, type LeasePort } from "./run-lifecycle.ts";

const AGENT_DIR = process.env.PI_CODING_AGENT_DIR ?? join(homedir(), ".pi", "agent");
const CONFIG_PATH = join(AGENT_DIR, "llm-queue.json");
const MODELS_JSON_PATH = join(AGENT_DIR, "models.json");
const SOCKET_PATH = join(AGENT_DIR, "llm-queue.sock");
// URL.pathname is percent-encoded: decode so paths with spaces/non-ASCII resolve.
const DAEMON_PATH = decodeURIComponent(new URL("daemon.js", import.meta.url).pathname);
interface QueueEntry {
	maxStreams?: number;
	enabled?: boolean;
	/** Per-queue lease TTL: the daemon honours it, so the client's beats must too. */
	leaseTtlMs?: number;
	/** Per-queue idle-yield window: the client must beat at most half of it. */
	idleYieldMs?: number;
	/** BaseUrls and/or provider names that share this queue (overrides baseUrl keying). */
	match?: string[];
}

/**
 * Role from the neutral env contract, read as plain strings (zero imports, so the queue
 * works with or without pi-subagents): explicit PI_QUEUE_ROLE wins, then a pi-subagents
 * child hint, then default parent.
 */
export function resolveRole(env: Record<string, string | undefined>): Role {
	const explicit = env.PI_QUEUE_ROLE;
	if (explicit === "child" || explicit === "parent") return explicit;
	if (env.PI_SUBAGENT_CHILD === "1" || env.PI_SUBAGENT_PARENT_SESSION) return "child";
	// pi-better-subagents always sets these on spawned children (spawnDetached env layer).
	if (env.PI_SUBAGENT_STEER_FILE || env.PI_SUBAGENT_PREFLIGHT) return "child";
	return "parent";
}

/**
 * The `cacheRelease` policy defaults. The block is opt-in: a session whose role is in `roles`
 * tags every request with `headerName: sessionKey` (the inference server's parked-conversation
 * cache key), and when the session's whole lifecycle ends the extension POSTs `{ key: sessionKey }`
 * to the queue endpoint so a finished subagent cannot evict the parents' cached prefixes.
 * The endpoint contract is strata's: idempotent, unknown key = no-op.
 */
export const CACHE_RELEASE_DEFAULTS = {
	enabled: false,
	roles: ["child"] as string[],
	endpoint: "/v1/conversation/release",
	headerName: "X-Strata-Conversation-Key",
	timeoutMs: 2000,
};

/**
 * The pi Extension entry: registers the queued providers and the `/queue` command, and turns pi
 * events into Lease operations. pi calls it with its ExtensionAPI at load time; it registers
 * handlers and returns nothing. The config it reads may be missing or invalid — the session then
 * runs on the defaults and says so, rather than refusing to load.
 */
export default function (pi: ExtensionAPI) {
	const modelsJson = readProviders(MODELS_JSON_PATH);
	// Startup config load: any failure falls back to defaults and surfaces through ui.notify at
	// session_start (ui does not exist at module load).
	const loaded = loadValidConfig(CONFIG_PATH);
	let config = loaded.config;
	const configErrors = loaded.errors;
	let queues = (config.queues ?? {}) as Record<string, QueueEntry>;
	// Merged catalog: static models.json entries plus dynamic extension-registered providers
	// discovered from ctx.modelRegistry (e.g. pi-llama-swap's "llama-swap"). Built-in native cloud
	// providers are excluded because getRegisteredProviderIds() only returns extension registrations.
	let providerCatalog: Record<string, any> = { ...modelsJson };

	// The refresh period a queue's Holder needs: its own leaseTtlMs and idleYieldMs, resolved
	// through the same resolver the daemon uses, so client and daemon agree by construction (#98).
	// Deriving it from `defaults` alone lets a per-queue TTL lapse or a short idle window yield an
	// actively beating Holder (#81). The config-implied terms become the period through the terms
	// module (ADR 0009), which owns that derivation.
	//
	// It is the fallback period only: a held Lease is refreshed at the period its terms ask for
	// (#105), so this copy of the config never decides a Lease's life.
	const periodOf = (leaseTtlMs: number, idleYieldMs: number): number => periodForTerms(termsFor(leaseTtlMs, idleYieldMs));
	const queueBeatMs = (queueKey: string): number => {
		const entry = addressEndpoint(queueKey, queues, providerCatalog).entry as QueueEntry | undefined;
		const policy = resolveQueuePolicy(entry ?? {}, config.defaults ?? {});
		return periodOf(policy.leaseTtlMs, policy.idleYieldMs);
	};
	// The connection-wide bare renew refreshes every lease on the socket: it must run at the
	// smallest period any live lease could need, so it also covers a queue the defaults under-serve.
	const smallestBeatMs = (): number => {
		let min = Infinity;
		for (const [key, entry] of Object.entries(queues)) if (entry?.enabled !== false) min = Math.min(min, queueBeatMs(key));
		if (Number.isFinite(min)) return min;
		// No enabled queue: the defaults block alone.
		const policy = resolveQueuePolicy({}, config.defaults ?? {});
		return periodOf(policy.leaseTtlMs, policy.idleYieldMs);
	};

	const lease = new LeaseClient({
		socketPath: SOCKET_PATH,
		daemonPath: DAEMON_PATH,
		configPath: CONFIG_PATH,
		modelsJsonPath: MODELS_JSON_PATH,
		heartbeatMs: smallestBeatMs(),
		failOpen: config.defaults?.failOpen,
		queueTimeoutMs: config.defaults?.queueTimeoutMs,
	});
	const envRole: Role = resolveRole(process.env);
	const group = process.env.PI_QUEUE_GROUP;
	// /queue promote|demote overrides the env-resolved tier per session (one process can run several).
	const roleOverride = new Map<string, Role>();
	const currentRole = (sessionKey: string): Role => roleOverride.get(sessionKey) ?? envRole;

	// Base URLs each session's tagged requests actually addressed: on session_shutdown the
	// endpoint's parked conversation is released there, fire-and-forget.
	const taggedBaseUrls = new Map<string, Set<string>>();
	// Read live per use, so a cacheRelease edit applies with the rest of the config on hot-reload.
	const cacheReleasePolicy = () => ({ ...CACHE_RELEASE_DEFAULTS, ...(config.cacheRelease ?? {}) });

	/**
	 * Release the parked-conversation cache at each base URL a session's tagged requests used.
	 * Fire-and-forget: the endpoint is idempotent and every failure is swallowed and logged at
	 * debug level only — session shutdown must never block or fail on the release.
	 */
	const releaseCachedConversations = (sessionKey: string, baseUrls: ReadonlySet<string>): void => {
		const policy = cacheReleasePolicy();
		for (const baseUrl of baseUrls) {
			const debug = (reason: unknown) =>
				console.debug(`pi-llm-queue: cache release at ${baseUrl} skipped: ${reason instanceof Error ? reason.message : String(reason)}`);
			try {
				void fetch(new URL(policy.endpoint, baseUrl).toString(), {
					method: "POST",
					headers: { "content-type": "application/json" },
					body: JSON.stringify({ key: sessionKey }),
					signal: AbortSignal.timeout(policy.timeoutMs),
				}).then(
					(response) => {
						if (!response.ok) debug(`replied ${response.status}`);
					},
					debug,
				);
			} catch (error) {
				debug(error);
			}
		}
	};

	const queueKeyFor = (model: ExtensionContext["model"]): string | null =>
		model && providers.includes(model.provider) ? addressModel(model, queues, providerCatalog).queueKey : null;

	// The per-session lease port: the LeaseClient still keys every operation by session, so the
	// session key, tier, and group are bound here and the lifecycle never resolves any of them.
	const leasePortFor = (sessionKey: string): LeasePort => ({
		acquire: (queueKey, signal, handlers) =>
			lease.acquire(queueKey, sessionKey, currentRole(sessionKey), group, signal, handlers?.onQueued, handlers?.onWaitCap),
		release: (queueKey) => lease.release(queueKey, sessionKey),
		beat: (queueKey) => lease.beat(queueKey, sessionKey),
		// The refresh period of a held Lease: the one its terms ask for (#105), and the
		// config-implied fallback for a daemon that sends no terms. The fallback is the Extension's
		// business — it owns the config — and the terms module turns terms into a period
		// (ADR 0009).
		beatPeriodMs: (queueKey) => lease.beatPeriodMs(queueKey, sessionKey) ?? queueBeatMs(queueKey),
	});

	// Clocks at the edge (CODING_STANDARDS): the lifecycle takes time as a port, so its unit tests
	// move time exactly. unref keeps a pending Grace/Beat timer from holding pi's process open.
	const clock: Clock = {
		now: () => Date.now(),
		setTimeout: (fn, ms) => {
			const timer = setTimeout(fn, ms);
			timer.unref();
			return timer;
		},
		clearTimeout: (timer) => clearTimeout(timer as ReturnType<typeof setTimeout>),
	};

	const noUi = { status() {}, notify() {} };
	const safeNotify = (
		target: ExtensionContext | null,
		message: string,
		level: "info" | "warning" | "error",
	): boolean => {
		if (!target) return false;
		try {
			target.ui.notify(message, level);
			return true;
		} catch {
			// Stale ExtensionContext after session replacement or reload: ignore instead of crashing Pi.
			return false;
		}
	};
	const safeModelRegistry = (target: ExtensionContext | null): ExtensionContext["modelRegistry"] | null => {
		if (!target) return null;
		try {
			return target.modelRegistry ?? null;
		} catch {
			// Stale ExtensionContext after session replacement or reload.
			return null;
		}
	};
	const uiPort = (target: ExtensionContext) => ({
		status: (text: string | undefined) => {
			try {
				target.ui.setStatus("llm-queue", text);
			} catch {
				// Stale ExtensionContext after session replacement or reload.
			}
		},
		notify: (message: string, level: "info" | "warning" | "error") => safeNotify(target, message, level),
	});
	const registry = new SessionRegistry(
		(sessionKey) =>
			new RunLifecycle({
				sessionKey,
				lease: leasePortFor(sessionKey),
				clock,
				ui: noUi,
				// Read live on each tool start, so a config edit applies without a restart.
				blockingTools: () => config.defaults?.blockingTools ?? DEFAULTS.blockingTools,
			}),
	);

	let providers: string[] = [];
	// Only what we registered: unregistering a native-owned provider would drop the built-in.
	let registeredProviders = new Set<string>();
	// Providers discovered dynamically from modelRegistry (absent from models.json). Unregistering
	// them on config reload would wipe their owning extension's models/baseUrl, so queuedStream
	// passes them straight through when they leave `providers`.
	let dynamicProviders = new Set<string>();
	let registered = false;
	// Latest live ExtensionContext so async watchConfig callbacks never touch a stale captured ctx.
	let activeCtx: ExtensionContext | null = null;

	const queuedStream = (
		model: Model<Api>,
		context: TranscriptContext,
		options?: SimpleStreamOptions,
	): AssistantMessageEventStream => {
		if (!providers.includes(model.provider)) {
			const impl = model.api === "openai-completions" ? openAICompletionsApi() : getApiProvider(model.api);
			if (!impl) throw new Error(`pi-llm-queue: no stream implementation for api "${model.api}"`);
			return impl.streamSimple(model, context, options);
		}
		const out = createAssistantMessageEventStream();
		const queueKey = addressModel(model, queues, providerCatalog).queueKey;
		// Real sessions register at session_start/agent_start so two sessions in one process keep
		// separate leases. Unknown ephemeral options.sessionId values (e.g. Pi auto-compaction's
		// synthetic uuidv7(), which runs before agent_settled) must reuse the active session holding
		// queueKey instead of creating a phantom RunLifecycle that deadlocks behind its own parent.
		const sessionKey = registry.resolveSessionKey(options?.sessionId, queueKey);
		// Cache-release tagging: a request from a release role carries the session key as the
		// server's parked-cache key, and the base URL it addressed is tracked for the release at
		// session_shutdown. Parents (the default role) are untouched: their cache stays warm.
		const cacheRelease = cacheReleasePolicy();
		let streamOptions = options;
		if (cacheRelease.enabled && sessionKey && cacheRelease.roles.includes(currentRole(sessionKey))) {
			if (model.baseUrl) {
				const tracked = taggedBaseUrls.get(sessionKey) ?? new Set<string>();
				taggedBaseUrls.set(sessionKey, tracked);
				tracked.add(model.baseUrl);
			}
			streamOptions = { ...options, headers: { ...options?.headers, [cacheRelease.headerName]: sessionKey } };
		}
		registry
			.for(sessionKey)
			.withSlot(queueKey, options?.signal, async () => {
				const impl = model.api === "openai-completions" ? openAICompletionsApi() : getApiProvider(model.api);
				if (!impl) throw new Error(`pi-llm-queue: no stream implementation for api "${model.api}"`);
				for await (const event of impl.streamSimple(model, context, streamOptions)) out.push(event);
				out.end();
			})
			.catch((error) => {
				out.push({
					type: "error",
					reason: "error",
					error: {
						role: "assistant",
						content: [],
						api: model.api,
						provider: model.provider,
						model: model.id,
						usage: {
							input: 0,
							output: 0,
							cacheRead: 0,
							cacheWrite: 0,
							totalTokens: 0,
							cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
						},
						stopReason: "error",
						errorMessage: error instanceof Error ? error.message : String(error),
						timestamp: Date.now(),
					},
				});
				out.end();
			});
		return out;
	};

	// /queue [promote|demote]: promote/demote this session's tier, or print queue status.
	pi.registerCommand("queue", {
		description: "Queue status, or promote/demote this session's tier",
		handler: async (args: string, ctx: ExtensionContext) => {
			activeCtx = ctx;
			const arg = args.trim().toLowerCase();
			if (arg === "promote" || arg === "demote") {
				const role: Role = arg === "promote" ? "parent" : "child";
				const sid = ctx.sessionManager.getSessionId();
				roleOverride.set(sid, role);
				lease.setRole(sid, role); // re-tier a request already queued behind a long run
				ctx.ui.notify(`pi-llm-queue: session tier is now ${role}`, "info");
				return;
			}
			const s = await lease.status();
			if (!s) {
				ctx.ui.notify("pi-llm-queue: daemon unreachable", "info");
				return;
			}
			// A session reads as `id tier [group]`: the tier it holds or queues as, and its group label.
			const label = (entry: StatusSession) => `${entry.sessionKey} ${entry.role}${entry.group ? ` ${entry.group}` : ""}`;
			const lines = s.queues.map((q) => {
				const depth = (role: Role) => q.waiting.filter((w) => w.role === role).length;
				const waiters = q.waiting.map(label).join(", ");
				return `${q.queueKey}: slot ${q.holders.map(label).join(", ") || "free"} (${q.holders.length}/${q.maxStreams === null ? "passthrough" : q.maxStreams}) · waiting parent ${depth("parent")}, child ${depth("child")}${waiters ? ` (${waiters})` : ""} · switches ${q.switches}`;
			});
			ctx.ui.notify(lines.length ? lines.join("\n") : "pi-llm-queue: no queues", "info");
		},
	});

	// Merge static models.json providers with dynamic extension-registered providers from
	// ctx.modelRegistry (e.g. @danielmeneses/pi-llama-swap registering "llama-swap").
	// Built-in native cloud providers are not in getRegisteredProviderIds(), and native
	// extension providers are skipped here.
	const buildProviderCatalog = (modelRegistry: ExtensionContext["modelRegistry"]): Record<string, any> => {
		const catalog: Record<string, any> = { ...modelsJson };
		const registeredIds = modelRegistry.getRegisteredProviderIds?.() ?? [];
		const allModels = typeof modelRegistry.getAll === "function" ? modelRegistry.getAll() : [];
		for (const id of registeredIds) {
			if (modelRegistry.getRegisteredNativeProvider?.(id)) continue;
			const extCfg = modelRegistry.getRegisteredProviderConfig?.(id);
			const info = modelRegistry.getProvider?.(id);
			const regModels = allModels.filter((m) => m.provider === id);
			const staticEntry = modelsJson[id];
			const baseUrl = staticEntry?.baseUrl ?? extCfg?.baseUrl ?? info?.baseUrl ?? regModels[0]?.baseUrl;
			const api = staticEntry?.api ?? extCfg?.api ?? regModels[0]?.api;
			const models = staticEntry?.models?.length
				? staticEntry.models
				: regModels.length
					? regModels
					: (extCfg?.models ?? []);
			catalog[id] = {
				...(staticEntry ?? {}),
				...(baseUrl ? { baseUrl } : {}),
				...(api ? { api } : {}),
				models,
			};
		}
		return catalog;
	};

	// Registration is deferred to the first session so ctx gives us the model registry
	// (native-provider detection and dynamic extension providers) and ui.notify (unmatched keys).
	const registerQueuedProviders = (ctx: ExtensionContext, options?: { notifyUnmatched?: boolean }) => {
		const modelRegistry = safeModelRegistry(ctx);
		if (!modelRegistry) return; // stale ctx after session replacement/reload: keep current wrap set
		const notifyUnmatched = options?.notifyUnmatched ?? true;

		providerCatalog = buildProviderCatalog(modelRegistry);
		providers = queuedProviders(queues, providerCatalog);

		// Queue keys naming no provider in models.json or active extension registry.
		if (notifyUnmatched) {
			for (const [key, entry] of Object.entries(queues)) {
				if (entry?.enabled === false) continue;
				if (!membersOf(key, entry).some((k) => matchingProviders(k, providerCatalog).length))
					safeNotify(ctx, `pi-llm-queue: queue key "${key}" names no provider in models.json or active registry`, "warning");
			}
		}

		const wrapped = new Set<string>();
		for (const provider of providers) {
			// Provider ids owned by native extensions (e.g. built-in llama) must not be wrapped.
			if (modelRegistry.getRegisteredNativeProvider?.(provider)) {
				safeNotify(ctx, `pi-llm-queue: "${provider}" is owned by a native extension, left unqueued`, "info");
				continue;
			}
			const isDynamic = !(provider in modelsJson);
			if (isDynamic) dynamicProviders.add(provider);
			// Register with the api the wrapped models use; a model whose api differs streams
			// unqueued (composer matches streamSimple on api equality).
			const entry = providerCatalog[provider];
			const models = entry?.models ?? [];
			const api = entry?.api ?? models[0]?.api ?? "openai-completions";
			// Register provider once per unique API so all models are queued (#130), and still
			// wrap dynamic providers whose initial model discovery returned an empty list.
			const apis = new Set<string>();
			for (const model of models) apis.add((model as any).api || api);
			if (apis.size === 0) apis.add(api);
			for (const modelApi of apis) {
				pi.registerProvider(provider, { api: modelApi, streamSimple: queuedStream });
			}
			wrapped.add(provider);
		}
		for (const provider of registeredProviders) {
			if (!wrapped.has(provider) && !dynamicProviders.has(provider)) pi.unregisterProvider(provider);
		}
		// Keep dynamic providers tracked so later re-checks know they remain managed by queuedStream.
		const nextRegistered = new Set(wrapped);
		for (const provider of dynamicProviders) {
			if (registeredProviders.has(provider)) nextRegistered.add(provider);
		}
		registeredProviders = nextRegistered;
	};

	// Re-apply wrapping if a dynamic provider extension (like pi-llama-swap on refresh) called
	// unregisterProvider + registerProvider and cleared our streamSimple hook, or if a new dynamic
	// provider matching an enabled queue appeared after startup.
	const ensureQueuedProviders = (ctx: ExtensionContext) => {
		const modelRegistry = safeModelRegistry(ctx);
		if (!modelRegistry) return;
		const catalog = buildProviderCatalog(modelRegistry);
		const expected = queuedProviders(queues, catalog);
		const needsRefresh =
			expected.length !== providers.length ||
			expected.some((p) => !providers.includes(p)) ||
			(typeof modelRegistry.getRegisteredProviderConfig === "function" &&
				expected.some(
					(p) =>
						!modelRegistry.getRegisteredNativeProvider?.(p) &&
						modelRegistry.getRegisteredProviderConfig(p)?.streamSimple !== queuedStream,
				));
		if (needsRefresh) registerQueuedProviders(ctx, { notifyUnmatched: false });
	};

	// Hot-reload: a config edit re-resolves the wrapped provider set (pi applies provider
	// registration immediately); the daemon reloads the same file for queue policy. The client's
	// beat periods follow the Lease's terms, so a policy edit no longer decides how often a held
	// Lease is refreshed (#105); the live beats still restart under the current period.
	// shortcut: failOpen and queueTimeoutMs are read once at connect and take effect only on pi
	// restart; the daemon hot-reloads its own policy.
	// The watch lives in src/config-watch.js: it watches the directory (an atomic-save editor
	// replaces the file and a file watcher goes dead with it), and it is re-armed when it fails, so
	// a watch that died cannot leave the session on a stale provider set for good.
	const watchConfig = (initialCtx: ExtensionContext) => {
		let watchCtx: ExtensionContext | null = initialCtx;
		const notifyWatch = (message: string, level: "info" | "warning" | "error") => {
			if (safeNotify(watchCtx, message, level)) return;
			if (activeCtx && activeCtx !== watchCtx) {
				watchCtx = activeCtx;
				safeNotify(watchCtx, message, level);
			}
		};
		const liveWatchCtx = (): ExtensionContext | null => {
			if (safeModelRegistry(watchCtx)) return watchCtx;
			if (activeCtx && activeCtx !== watchCtx && safeModelRegistry(activeCtx)) {
				watchCtx = activeCtx;
				return watchCtx;
			}
			return null;
		};
		watchConfigFile(CONFIG_PATH, {
			onChange: () => {
				if (!existsSync(CONFIG_PATH)) return; // config deleted: keep the current wrap set
				const next = loadValidConfig(CONFIG_PATH);
				if (next.errors.length) {
					// A half-written file (invalid JSON) is a silent no-op: the last good config is kept.
					if (!next.invalidJson) notifyWatch(`pi-llm-queue: config not reloaded:\n${next.errors.join("\n")}`, "error");
					return;
				}
				config = next.config;
				queues = (config.queues ?? {}) as Record<string, QueueEntry>;
				lease.setHeartbeatMs(smallestBeatMs());
				registry.restartBeats(); // a live holder is never evicted by a policy edit
				const ctxNow = liveWatchCtx();
				if (ctxNow) registerQueuedProviders(ctxNow);
				notifyWatch("pi-llm-queue: config reloaded", "info");
			},
			onError: (error) => notifyWatch(`pi-llm-queue: config watch failed: ${error.message} — re-arming`, "error"),
		});
	};

	// Fresh install: no config file means the queue is inert. The Starter module writes one from the
	// user's own models.json or reconciles an existing file add-only (ADR 0001), and hands back the
	// adopted config so this session registers the created / reconciled keys. The once-per-process
	// guard stays here: a second session in the same pi process does not scaffold.
	const scaffoldStarterConfig = (ctx: ExtensionContext) => {
		const modelRegistry = safeModelRegistry(ctx);
		const isNativeOwned = (name: string) => !!modelRegistry?.getRegisteredNativeProvider?.(name);
		const result = ensureStarterConfig({ configPath: CONFIG_PATH, providers: modelsJson, isNativeOwned });
		switch (result.status) {
			case "created":
			case "reconciled": {
				config = result.config;
				queues = (config.queues ?? {}) as Record<string, QueueEntry>;
				if (result.status === "created") {
					const enabled = Object.values(queues).filter((entry) => entry?.enabled !== false).length;
					safeNotify(
						ctx,
						`pi-llm-queue: created ${CONFIG_PATH} — ${enabled} self-hosted endpoint(s) queued. Tune "enabled" / "maxStreams" there, see status with /queue.`,
						"info",
					);
				} else {
					safeNotify(
						ctx,
						`pi-llm-queue: added ${result.added.join(", ")} to ${CONFIG_PATH} — self-hosted endpoint(s) queued; nothing existing was changed. Tune "enabled" / "maxStreams" there, see status with /queue.`,
						"info",
					);
				}
				return;
			}
			case "failed": {
				const detail = {
					unreadable: `could not read ${CONFIG_PATH}; no Starter config was applied`,
					unwritable: `could not write ${CONFIG_PATH}; the wrapped provider set may be incomplete`,
					unstable: `wrote ${CONFIG_PATH} but could not adopt it; restart pi to load it`,
				}[result.reason];
				safeNotify(ctx, `pi-llm-queue: ${detail}`, "warning");
				return;
			}
			// Every untouched reason is silent: a rejected config is already reported at session start.
			case "untouched":
				return;
		}
	};

	pi.on("session_start", (_event, ctx) => {
		activeCtx = ctx;
		registry.for(ctx.sessionManager.getSessionId()).setUi(uiPort(ctx));
		if (configErrors.length) safeNotify(ctx, `pi-llm-queue: config rejected, running with defaults:\n${configErrors.join("\n")}`, "error");
		if (!registered) {
			registered = true;
			scaffoldStarterConfig(ctx);
			registerQueuedProviders(ctx);
			watchConfig(ctx);
		} else {
			ensureQueuedProviders(ctx);
		}
	});

	pi.on("session_tree", (_event, ctx) => {
		activeCtx = ctx;
	});

	pi.on("model_select", (_event, ctx) => {
		activeCtx = ctx;
		ensureQueuedProviders(ctx);
	});

	pi.on("agent_start", async (_event, ctx) => {
		activeCtx = ctx;
		ensureQueuedProviders(ctx);
		await registry.for(ctx.sessionManager.getSessionId()).startRun(queueKeyFor(ctx.model), ctx.signal);
	});

	// Blocking-tool nesting (#57): while a tool that waits on another agent or the user is in
	// flight, the run-scoped Beat pauses, so idle-yield hands the Slot to the very agent the Run
	// waits on. Compute tools keep beating. The set is config: defaults.blockingTools.
	pi.on("tool_execution_start", (event, ctx) => {
		activeCtx = ctx;
		registry.for(ctx.sessionManager.getSessionId()).parkOnTool(event.toolCallId, event.toolName);
	});
	pi.on("tool_execution_end", (event, ctx) => {
		activeCtx = ctx;
		registry.for(ctx.sessionManager.getSessionId()).leaveTool(event.toolCallId);
	});

	pi.on("agent_settled", (_event, ctx) => {
		activeCtx = ctx;
		registry.for(ctx.sessionManager.getSessionId()).settleRun();
	});

	pi.on("session_shutdown", (_event, ctx) => {
		if (activeCtx === ctx) activeCtx = null;
		const sessionKey = ctx.sessionManager.getSessionId();
		registry.for(sessionKey).shutdown();
		// The session's whole lifecycle ended (not the per-turn lease release, which would kill
		// multi-turn caching): drop the endpoint's parked conversation for every base URL this
		// session's tagged requests used. Fire-and-forget — never blocks or fails the shutdown.
		if (cacheReleasePolicy().enabled) {
			const baseUrls = taggedBaseUrls.get(sessionKey);
			taggedBaseUrls.delete(sessionKey);
			if (baseUrls?.size) releaseCachedConversations(sessionKey, baseUrls);
		}
		// The last session of this pi process says bye: the daemon counts this connection, so the
		// idle-exit arms at the word and a lingering process cannot keep stale daemon code alive.
		if (registry.forget(sessionKey)) lease.bye();
	});
}
