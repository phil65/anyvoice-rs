import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { VoiceClient, splitSentences } from "./index.js";

test("splitSentences preserves decimals, versions, URLs, and abbreviations", () => {
  const out = splitSentences(
    "Dr. Smith shipped v0.5.1 today! Visit https://example.com for 3.14 mm parts.",
    10,
  );
  assert.deepEqual(out, [
    "Dr. Smith shipped v0.5.1 today!",
    "Visit https://example.com for 3.14 mm parts.",
  ]);
});

test("VoiceClient exposes providerId and withCache", () => {
  const edge = VoiceClient.edge("en-US-EmmaMultilingualNeural");
  assert.equal(edge.providerId, "edge");
  const cached = edge.withCache(path.join(os.tmpdir(), "anyvoice-node-cache-unit"));
  assert.equal(cached.providerId, "edge");

  assert.equal(VoiceClient.openrouter({ apiKey: "test", model: "hexgrad/kokoro-82m" }).providerId, "openrouter");
  assert.equal(VoiceClient.gemini({ apiKey: "test", voice: "Kore" }).providerId, "gemini");
  assert.equal(VoiceClient.cartesia({ apiKey: "test", model: "sonic-3" }).providerId, "cartesia");
  assert.equal(VoiceClient.deepgram({ apiKey: "test", voice: "aura-2-orion-en" }).providerId, "deepgram");
});

test("live Edge TTS synthesis + word timings + disk cache", { skip: process.env.ANYVOICE_LIVE !== "1" }, async () => {
  const cacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "anyvoice-node-live-"));
  try {
    const tts = VoiceClient.edge().withCache(cacheDir);
    const audio = await tts.synthesize("Hello from Rust-backed Node bindings.");
    assert.equal(audio.sampleRate, 24000);
    assert.equal(audio.channels, 1);
    assert.ok(audio.durationMs > 500, `expected > 500ms, got ${audio.durationMs}`);
    assert.equal(audio.wav.subarray(0, 4).toString("ascii"), "RIFF");
    assert.ok(audio.timings.length >= 4, `expected word timings, got ${audio.timings.length}`);
    assert.ok(audio.vtt.startsWith("WEBVTT"));

    const t0 = performance.now();
    const cachedAudio = await tts.synthesize("Hello from Rust-backed Node bindings.");
    const elapsed = performance.now() - t0;
    assert.equal(cachedAudio.durationMs, audio.durationMs);
    assert.ok(elapsed < 100, `expected cache hit < 100ms, took ${elapsed.toFixed(1)}ms`);
  } finally {
    fs.rmSync(cacheDir, { recursive: true, force: true });
  }
});
