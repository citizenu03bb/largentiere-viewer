import { afterEach, describe, expect, it, vi } from 'vitest';
import { ChromeModel } from './chromeModel';

type FakeSession = { destroy: ReturnType<typeof vi.fn> };

afterEach(() => {
  delete (globalThis as { LanguageModel?: unknown }).LanguageModel;
});

describe('ChromeModel.load (audit L7)', () => {
  it('destroys the sibling session when one of the two fails to start', async () => {
    const made: FakeSession[] = [];
    (globalThis as { LanguageModel?: unknown }).LanguageModel = {
      create: vi.fn(async (opts: { initialPrompts: { content: string }[] }) => {
        if (opts.initialPrompts[0].content === 'answer') {
          // Fails after the plan session has been created.
          await new Promise((r) => setTimeout(r, 5));
          throw new Error('out of memory');
        }
        const s = { destroy: vi.fn() };
        made.push(s);
        return s;
      }),
    };
    const model = new ChromeModel();
    await expect(model.load(['plan', 'answer'])).rejects.toThrow('out of memory');
    await new Promise((r) => setTimeout(r, 10));
    expect(made).toHaveLength(1);
    expect(made[0].destroy).toHaveBeenCalledTimes(1);
  });

  it('destroys a sibling that is still starting when the other fails first', async () => {
    const made: FakeSession[] = [];
    (globalThis as { LanguageModel?: unknown }).LanguageModel = {
      create: vi.fn(async (opts: { initialPrompts: { content: string }[] }) => {
        if (opts.initialPrompts[0].content === 'answer') throw new Error('no model');
        await new Promise((r) => setTimeout(r, 10)); // still downloading when the other fails
        const s = { destroy: vi.fn() };
        made.push(s);
        return s;
      }),
    };
    const model = new ChromeModel();
    await expect(model.load(['plan', 'answer'])).rejects.toThrow('no model');
    await new Promise((r) => setTimeout(r, 30));
    expect(made[0].destroy).toHaveBeenCalledTimes(1);
  });
});
