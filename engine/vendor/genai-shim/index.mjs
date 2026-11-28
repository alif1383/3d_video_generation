/**
 * Lightweight zero-dependency fallback shim for `@google/genai` when running
 * Frame-Gen Studio standalone via `agy-node` without `node_modules`.
 *
 * Allows every offline / local GPU command (`doctor`, `config`, `framegen`,
 * `videogen`, `slice`, `render`, `voice-clone`, `export`, `dev`) to load cleanly
 * with zero `npm install`, while providing a clear setup hint if live cloud
 * Gemini SDK commands are invoked.
 */
export class GoogleGenAI {
  constructor(opts = {}) {
    this.apiKey = opts.apiKey;
    const hint =
      'Cloud Gemini SDK (`@google/genai`) is not installed in this zero-dependency standalone workspace. ' +
      'For zero-API-key hero images use Antigravity\'s built-in `image-generator` subagent, ' +
      'for local voices run `voice-clone setup`, or install `@google/genai` (`pnpm install`) for Gemini TTS/Voice Design.';
    this.interactions = {
      create: async () => {
        throw new Error(hint);
      },
    };
    this.models = {
      generateContent: async () => {
        throw new Error(hint);
      },
    };
  }
}

export default { GoogleGenAI };
