import { JSDOM } from 'jsdom';

const dom = new JSDOM('<!doctype html><html><body><div id="root"></div></body></html>', {
  url: 'http://127.0.0.1:5173/',
});

const win = dom.window;

Object.defineProperty(globalThis, 'window', { value: win, configurable: true });
Object.defineProperty(globalThis, 'document', { value: win.document, configurable: true });
Object.defineProperty(globalThis, 'navigator', { value: win.navigator, configurable: true });

for (const key of [
  'HTMLElement',
  'Element',
  'Node',
  'HTMLDialogElement',
  'Event',
  'MouseEvent',
  'KeyboardEvent',
  'CustomEvent',
  'getComputedStyle',
  'requestAnimationFrame',
  'cancelAnimationFrame',
  'MutationObserver',
]) {
  if (key in win) {
    Object.defineProperty(globalThis, key, {
      value: win[key as keyof typeof win],
      configurable: true,
    });
  }
}

const dialogProto = win.HTMLDialogElement?.prototype;
if (dialogProto) {
  if (!dialogProto.showModal) {
    dialogProto.showModal = function showModal(this: HTMLDialogElement) {
      this.setAttribute('open', '');
    };
  }
  if (!dialogProto.close) {
    dialogProto.close = function close(this: HTMLDialogElement) {
      this.removeAttribute('open');
      this.dispatchEvent(new win.Event('close'));
    };
  }
}
