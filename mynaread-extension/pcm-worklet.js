class PCMWorkletProcessor extends AudioWorkletProcessor {
    constructor() {
        super();
        this.batchFrames = 2048;
        this.buffer = new Float32Array(this.batchFrames * 2);
        this.offset = 0;
    }

    process(inputs) {
        const input = inputs[0];
        if (!input || !input.length) return true;

        const left = input[0];
        const right = input[1] || left;
        if (!left || !left.length) return true;

        for (let i = 0; i < left.length; i++) {
            this.buffer[this.offset++] = left[i];
            this.buffer[this.offset++] = right[i];
            if (this.offset >= this.buffer.length) {
                const out = this.buffer;
                this.port.postMessage(out.buffer, [out.buffer]);
                this.buffer = new Float32Array(this.batchFrames * 2);
                this.offset = 0;
            }
        }
        return true;
    }
}

registerProcessor('pcm-worklet', PCMWorkletProcessor);