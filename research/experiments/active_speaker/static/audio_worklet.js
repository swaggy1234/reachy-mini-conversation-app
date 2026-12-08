/* Capture Float32 mic/robot audio → Int16 PCM frames posted to main thread. */
class PcmTapProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = [];
    this._frames = 1600; // 100 ms @ 16 kHz after resample hint from main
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
