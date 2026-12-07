/**
 * WebAssembly browser runtime loader for runtime_wasm/prometheus_pico.wasm.
 * Instantiates the WASI-reactor C99 .pico runtime in the browser with minimal WASI stubs.
 */
export async function loadPrometheusWasm(wasmUrl = "./prometheus_pico.wasm") {
  let memoryRef = null;
  const wasiStub = {
    args_get: () => 0,
    args_sizes_get: (argcPtr, argvBufSizePtr) => {
      const dv = new DataView(memoryRef.buffer);
      dv.setUint32(argcPtr, 0, true);
      dv.setUint32(argvBufSizePtr, 0, true);
      return 0;
    },
    environ_get: () => 0,
    environ_sizes_get: (cntPtr, szPtr) => {
      const dv = new DataView(memoryRef.buffer);
      dv.setUint32(cntPtr, 0, true);
      dv.setUint32(szPtr, 0, true);
      return 0;
    },
    clock_time_get: () => 0,
    fd_close: () => 0,
    fd_fdstat_get: () => 0,
    fd_seek: () => 0,
    fd_read: () => 0,
    fd_write: () => 0,
    proc_exit: (code) => { throw new Error(`WASM proc_exit(${code})`); },
  };
  const resp = await fetch(wasmUrl);
  const bytes = await resp.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {
    wasi_snapshot_preview1: wasiStub,
  });
  memoryRef = instance.exports.memory;
  if (instance.exports._initialize) {
    instance.exports._initialize();
  }
  return {
    exports: instance.exports,
    openPicoModel(uint8Bytes, mode = 1) {
      const ex = instance.exports;
      const bufPtr = ex.malloc(uint8Bytes.byteLength);
      const statusPtr = ex.malloc(4);
      new Uint8Array(ex.memory.buffer, bufPtr, uint8Bytes.byteLength).set(uint8Bytes);
      const handle = ex.prom_pico_open_buffer(bufPtr, uint8Bytes.byteLength, mode, 1, statusPtr);
      const status = new DataView(ex.memory.buffer).getInt32(statusPtr, true);
      ex.free(statusPtr);
      if (!handle || status !== 0) {
        ex.free(bufPtr);
        throw new Error(`WASM pico load failed with status ${status}`);
      }
      const inDim = ex.prom_pico_in_dim(handle);
      const outDim = ex.prom_pico_out_dim(handle);
      const obsPtr = ex.malloc(inDim * 4);
      const logitsPtr = ex.malloc(outDim * 4);
      return {
        inDim,
        outDim,
        reset() { ex.prom_pico_reset(handle); },
        step(obsArray) {
          new Float32Array(ex.memory.buffer, obsPtr, inDim).set(obsArray);
          const act = ex.prom_pico_step(handle, obsPtr, logitsPtr);
          const logits = Array.from(new Float32Array(ex.memory.buffer, logitsPtr, outDim));
          return { action: act, logits };
        },
        close() {
          ex.free(obsPtr);
          ex.free(logitsPtr);
          ex.prom_pico_close(handle);
          ex.free(bufPtr);
        }
      };
    }
  };
}
