// Streaming filters that hold back a tagged span (`<think>...</think>`,
// `<tool_call>...</tool_call>`) and pass everything else through, never
// emitting a trailing fragment that might still grow into an opening tag.

class SpanFilter {
  /** Every piece pushed, untouched, so the end-of-stream parse sees the whole reply. */
  full = "";
  /** What was inside the spans. */
  withheld = "";
  private pending = "";
  private inside = false;

  constructor(
    private readonly open: string,
    private readonly close: string,
    /** What an unclosed span is at the end: text the caller may see, or not. */
    private readonly releaseUnterminated: boolean,
  ) {}

  push(text: string): string {
    this.full += text;
    this.pending += text;
    let out = "";
    for (;;) {
      if (this.inside) {
        const closed = this.pending.indexOf(this.close);
        if (closed === -1) return out;
        this.withheld += this.pending.slice(0, closed);
        this.pending = this.pending.slice(closed + this.close.length);
        this.inside = false;
      }
      const opened = this.pending.indexOf(this.open);
      if (opened !== -1) {
        out += this.pending.slice(0, opened);
        this.pending = this.pending.slice(opened + this.open.length);
        this.inside = true;
        continue;
      }
      const cut = this.pending.length - this.partialOpenSuffix();
      out += this.pending.slice(0, cut);
      this.pending = this.pending.slice(cut);
      return out;
    }
  }

  flush(): string {
    let tail: string;
    if (this.inside) {
      this.withheld += this.pending;
      tail = this.releaseUnterminated ? this.open + this.pending : "";
    } else {
      tail = this.pending;
    }
    this.pending = "";
    this.inside = false;
    return tail;
  }

  private partialOpenSuffix(): number {
    for (let length = Math.min(this.pending.length, this.open.length - 1); length > 0; length--) {
      if (this.pending.endsWith(this.open.slice(0, length))) return length;
    }
    return 0;
  }
}

/** Holds back `<think>` blocks: reasoning is kept in `withheld`, never shown as answer. */
export class ThinkFilter extends SpanFilter {
  constructor() {
    super("<think>", "</think>", false);
  }
}

/** Holds back `<tool_call>` blocks: they arrive parsed on the final response. */
export class ToolCallFilter extends SpanFilter {
  constructor() {
    super("<tool_call>", "</tool_call>", true);
  }
}
