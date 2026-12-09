// Gemini Nano, the model built into Chrome (the Prompt API, `LanguageModel`). Chrome downloads
// it once for all sites and runs it on this computer. Tested on the Ask questions (2026-12-09):
// with the plan held to the JSON schema it plans as well as Gemma 4 E2B; without the schema it
// often writes a schema instead of a plan, so plans always go through `responseConstraint`.

export const CHROME_LABEL = 'Gemini Nano (built into Chrome)';

// After an out-of-memory error the model service restarts; a stuck prompt is abandoned.
const TIMEOUT_MS = 120_000;

type Availability = 'available' | 'downloadable' | 'downloading' | 'unavailable';
type LanguageOptions = {
  expectedInputs?: { type: 'text'; languages: string[] }[];
  expectedOutputs?: { type: 'text'; languages: string[] }[];
};
type CreateOptions = LanguageOptions & {
  initialPrompts?: { role: 'system'; content: string }[];
  signal?: AbortSignal;
  monitor?: (m: EventTarget) => void;
};
type PromptOptions = { responseConstraint?: object; omitResponseConstraintInput?: boolean; signal?: AbortSignal };
interface Session {
  prompt(input: string, options?: PromptOptions): Promise<string>;
  promptStreaming(input: string, options?: PromptOptions): AsyncIterable<string>;
  clone(options?: { signal?: AbortSignal }): Promise<Session>;
  destroy(): void;
}
interface LanguageModelStatic {
  availability(options?: LanguageOptions): Promise<Availability>;
  create(options?: CreateOptions): Promise<Session>;
}
const api = (): LanguageModelStatic | undefined => (globalThis as { LanguageModel?: LanguageModelStatic }).LanguageModel;

// Questions come in English or French; the answer follows the question's language.
const LANGUAGES: LanguageOptions = {
  expectedInputs: [{ type: 'text', languages: ['en', 'fr'] }],
  expectedOutputs: [{ type: 'text', languages: ['en', 'fr'] }],
};

export type ChromeStatus = Availability | 'absent';

/** Whether this browser has Chrome's built-in model, and whether it is already downloaded. */
export async function chromeModelStatus(): Promise<ChromeStatus> {
  const lm = api();
  if (!lm) return 'absent';
  return lm.availability(LANGUAGES).catch(() => 'unavailable' as const);
}

export class ChromeModel {
  // One session per system prompt, cloned for each question so questions don't see each other.
  private bases = new Map<string, Promise<Session>>();

  /**
   * Start the model with the given system prompts. If Chrome still has to download it, this
   * starts the download (it needs a click) and reports its progress from 0 to 1.
   */
  async load(systems: string[], onProgress?: (fraction: number) => void): Promise<void> {
    const monitor = (m: EventTarget) =>
      m.addEventListener('downloadprogress', (e) => onProgress?.((e as ProgressEvent).loaded));
    try {
      await Promise.all(systems.map((s, i) => this.base(s, i === 0 ? monitor : undefined)));
    } catch (e) {
      // One session failing must not leave its sibling (already created, or still being) holding memory.
      this.dispose();
      throw e;
    }
  }

  private base(system: string, monitor?: (m: EventTarget) => void): Promise<Session> {
    let s = this.bases.get(system);
    if (!s) {
      const lm = api();
      if (!lm) return Promise.reject(new Error('This browser has no built-in model.'));
      s = lm.create({ ...LANGUAGES, initialPrompts: [{ role: 'system', content: system }], monitor });
      s.catch(() => this.bases.delete(system));
      this.bases.set(system, s);
    }
    return s;
  }

  /** One question to the model; `schema` holds the reply to that JSON schema. Retried once. */
  async chat(system: string, user: string, onToken?: (text: string) => void, schema?: object): Promise<string> {
    try {
      return await this.once(system, user, onToken, schema);
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') throw e;
      // A timeout is final: retrying would make a stuck question wait twice as long.
      if (e instanceof DOMException && e.name === 'TimeoutError') {
        this.dispose();
        throw new Error("Chrome's model stopped responding. Ask again to restart it.");
      }
      // The model service sometimes disconnects ("UnknownError"); a fresh session usually works.
      void this.bases.get(system)?.then((s) => s.destroy(), () => undefined);
      this.bases.delete(system);
      return this.once(system, user, onToken, schema);
    }
  }

  private async once(system: string, user: string, onToken?: (text: string) => void, schema?: object): Promise<string> {
    const signal = AbortSignal.timeout(TIMEOUT_MS);
    const session = await (await this.base(system)).clone({ signal });
    try {
      if (schema) return await session.prompt(user, { responseConstraint: schema, omitResponseConstraintInput: true, signal });
      let text = '';
      for await (const chunk of session.promptStreaming(user, { signal })) {
        // Chrome streams the new text; older builds streamed the whole text so far.
        text = text && chunk.startsWith(text) ? chunk : text + chunk;
        onToken?.(text);
      }
      return text;
    } finally {
      session.destroy();
    }
  }

  /** Free the model's memory; it starts again (in a few seconds) on the next question. */
  dispose() {
    for (const s of this.bases.values()) void s.then((x) => x.destroy(), () => undefined);
    this.bases.clear();
  }
}
