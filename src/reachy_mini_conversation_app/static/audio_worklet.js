/* Capture Float32 WebRTC robot audio → Int16 PCM frames for /mic_pcm. */
class PcmTapProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    // Default ~200 ms at the AudioContext rate (often 48000); main thread resamples.
    // Larger batches cut /mic_pcm HTTP overhead without a second WebRTC client.
    this._frames = Math.max(320, Number(opts.frames) || 9600);
    this._buf = [];
  }
  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const ch = input[0];
    for (let i = 0; i < ch.length; i++) this._buf.push(ch[i]);
    while (this._buf.length >= this._frames) {
      const slice = this._buf.splice(0, this._frames);
      const pcm = new Int16Array(slice.length);
      for (let i = 0; i < slice.length; i++) {
        let s = Math.max(-1, Math.min(1, slice[i]));
        pcm[i] = (s * 32767) | 0;
      }
      this.port.postMessage(pcm.buffer, [pcm.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm-tap", PcmTapProcessor);
