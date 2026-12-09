// The model cache: pinned revision, size/checksum verification, rename, stale-file cleanup.
// OPFS does not exist in node, so a small in-memory directory stands in for it.
import { createHash } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { DECODER_URL, EMBED_URL, EXPECTED, MODEL_ID, MODEL_REVISION, opfsCache, opfsName, removeStale, rename } from './opfs';

function fakeDir(opts: { move: boolean }) {
  const files = new Map<string, Uint8Array>();
  const moves: string[] = [];
  const handle = (name: string) => {
    const h: Record<string, unknown> = {
      getFile: async () => {
        const b = files.get(name);
        if (!b) throw new Error('NotFound');
        return new File([b as Uint8Array<ArrayBuffer>], name);
      },
      createWritable: async () => {
        const chunks: Uint8Array[] = [];
        return {
          write: async (c: Uint8Array | Blob) => {
            chunks.push(c instanceof Blob ? new Uint8Array(await c.arrayBuffer()) : new Uint8Array(c));
          },
          close: async () => files.set(name, new Uint8Array(Buffer.concat(chunks))),
          abort: async () => undefined,
        };
      },
    };
    if (opts.move) {
      h.move = async (to: string) => {
        moves.push(`${name}->${to}`);
        files.set(to, files.get(name)!);
        files.delete(name);
      };
    }
    return h;
  };
  const dir = {
    getFileHandle: async (name: string, o?: { create?: boolean }) => {
      if (!files.has(name)) {
        if (!o?.create) throw new Error('NotFound');
        files.set(name, new Uint8Array());
      }
      return handle(name);
    },
    removeEntry: async (name: string) => {
      if (!files.delete(name)) throw new Error('NotFound');
    },
    async *keys() {
      for (const k of [...files.keys()]) yield k;
    },
  };
  return { dir, files, moves };
}

let fs: ReturnType<typeof fakeDir>;
const install = (move = false) => {
  fs = fakeDir({ move });
  vi.stubGlobal('navigator', { storage: { getDirectory: async () => fs.dir } });
};
const bytes = (n: number, seed = 1) => Uint8Array.from({ length: n }, (_, i) => (i * 7 + seed) & 255);
const sha = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');
const chunked = (b: Uint8Array, size: number, stopAt = b.length) =>
  new Response(
    new ReadableStream<Uint8Array>({
      start(c) {
        for (let i = 0; i < stopAt; i += size) c.enqueue(b.slice(i, Math.min(i + size, stopAt)));
        c.close();
      },
    }),
    { headers: { 'content-length': String(b.length) } },
  );
const text = async (r: Response | undefined) => new Uint8Array(await r!.arrayBuffer());

beforeEach(() => install());
afterEach(() => vi.unstubAllGlobals());

describe('pinned model revision', () => {
  it('pins URLs to a commit, never main', () => {
    expect(MODEL_REVISION).toMatch(/^[0-9a-f]{40}$/);
    for (const u of [EMBED_URL, DECODER_URL]) {
      expect(u).toContain(`/resolve/${MODEL_REVISION}/`);
      expect(u).not.toContain('/resolve/main/');
      expect(EXPECTED[u].size).toBeGreaterThan(0);
      expect(EXPECTED[u].sha256).toMatch(/^[0-9a-f]{64}$/);
    }
  });
});

describe('opfsCache', () => {
  it('stores and returns an unchecked URL', async () => {
    const url = 'https://example.org/other.bin';
    const b = bytes(1000);
    await opfsCache.put(url, chunked(b, 300));
    expect(await text(await opfsCache.match(url))).toEqual(b);
    expect([...fs.files.keys()]).toEqual([opfsName(url)]);
  });

  describe('with an expected checksum', () => {
    const url = 'https://example.org/gemma-4-E2B-it-ONNX/resolve/x/test.onnx_data';
    const b = bytes(5000);
    const saved = EXPECTED[url];
    beforeEach(() => {
      EXPECTED[url] = { size: b.length, sha256: sha(b) };
    });
    afterEach(() => {
      if (saved) EXPECTED[url] = saved;
      else delete EXPECTED[url];
    });

    it('stores matching bytes streamed in several chunks', async () => {
      await opfsCache.put(url, chunked(b, 777));
      expect(await text(await opfsCache.match(url))).toEqual(b);
      expect([...fs.files.keys()]).toEqual([opfsName(url)]);
    });

    it('rejects same-length wrong bytes and leaves no file', async () => {
      const bad = bytes(b.length, 2);
      await expect(opfsCache.put(url, chunked(bad, 777))).rejects.toThrow(/checksum/);
      expect([...fs.files.keys()]).toEqual([]);
    });

    it('rejects a truncated stream and leaves no file', async () => {
      await expect(opfsCache.put(url, chunked(b, 777, 3000))).rejects.toThrow(/checksum/);
      expect([...fs.files.keys()]).toEqual([]);
    });

    it('does not match a stored file of the wrong size', async () => {
      fs.files.set(opfsName(url), b.slice(0, 100));
      expect(await opfsCache.match(url)).toBeUndefined();
      fs.files.set(opfsName(url), b);
      expect(await opfsCache.match(url)).toBeDefined();
    });
  });
});

describe('rename', () => {
  it('uses move() when the handle has it', async () => {
    install(true);
    fs.files.set('a', bytes(10));
    await rename(fs.dir as unknown as FileSystemDirectoryHandle, 'a', 'b');
    expect(fs.moves).toEqual(['a->b']);
    expect([...fs.files.keys()]).toEqual(['b']);
  });

  it('copies then removes the old name without move()', async () => {
    install(false);
    const b = bytes(10);
    fs.files.set('a', b);
    await rename(fs.dir as unknown as FileSystemDirectoryHandle, 'a', 'b');
    expect([...fs.files.keys()]).toEqual(['b']);
    expect(fs.files.get('b')).toEqual(b);
  });
});

describe('removeStale', () => {
  it('removes only files of another revision', async () => {
    const current = opfsName(`https://huggingface.co/${MODEL_ID}/resolve/${MODEL_REVISION}/`);
    const old = opfsName(`https://huggingface.co/${MODEL_ID}/resolve/main/onnx/decoder_model_merged_q4.onnx_data`);
    const keep = [`${current}onnx_decoder.onnx_data`, `${current}onnx_decoder.onnx_data.part`, 'https_cdn.example_ort-wasm-simd.wasm'];
    for (const n of [...keep, old]) fs.files.set(n, bytes(3));
    await removeStale();
    expect([...fs.files.keys()].sort()).toEqual([...keep].sort());
  });
});
