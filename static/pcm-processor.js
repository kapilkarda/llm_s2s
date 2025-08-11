class PCMProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this.bufferSize = 1024; // Process in chunks of 1024 samples
      this.buffer = new Float32Array(this.bufferSize);
      this.bufferIndex = 0;
    }
  
    process(inputs) {
      const input = inputs[0][0]; // Get mono channel
      if (!input) return true;
  
      // Fill our buffer
      for (let i = 0; i < input.length; i++) {
        this.buffer[this.bufferIndex++] = input[i];
  
        // When buffer is full, send it
        if (this.bufferIndex >= this.bufferSize) {
          this.port.postMessage(this.buffer);
          this.buffer = new Float32Array(this.bufferSize);
          this.bufferIndex = 0;
        }
      }
  
      return true;
    }
  }
  
  registerProcessor('pcm-processor', PCMProcessor); 