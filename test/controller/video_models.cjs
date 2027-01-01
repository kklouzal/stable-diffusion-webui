// A1111's video models (GET /api/video/options), shortened, for the browser tests.
const range = (min, max, value) => ({ min, max, default: value });
module.exports = [
  { id: 'minimax-h3', label: 'MiniMax-H3 · best', summary: 'Faithful.', prompt_tip: 'Say what moves.', available: true, missing: [], notice: '', default_size: 1, size_step: 32,
    modes: [{ id: 'fast', label: 'Fast', steps: 8, min_steps: 6, max_steps: 12, hint: '' }, { id: 'best', label: 'Best', steps: 20, min_steps: 12, max_steps: 50, hint: '' }],
    sizes: [{ label: 'Draft', megapixels: 0.4 }, { label: 'Full', megapixels: 1.05 }], seconds: range(4, 15, 5), fps: [24], negative_prompt: null, negative_note: '', guidance: null, image_strength: null, sparse_hint: 'Twice as fast.', easycache_hint: 'Fewer steps.', small_first_hint: 'Small, then large.' },
  { id: 'ltx-2.5', label: 'LTX-2.5 · fastest', summary: 'Quick.', prompt_tip: 'One paragraph.', available: true, missing: [], notice: '', default_size: 0, size_step: 64,
    modes: [{ id: 'standard', label: 'Standard', steps: 11, min_steps: 11, max_steps: 11, hint: '' }],
    sizes: [{ label: 'Full', megapixels: 1.05 }], seconds: range(2, 20, 5), fps: [24, 48], negative_prompt: 'blurry', negative_note: 'Above 1', guidance: range(1, 4, 1), image_strength: range(0.3, 1, 0.7), sparse_hint: null, easycache_hint: null, small_first_hint: null },
];
