// Keep the Markdown source readable if the diagram renderer is unavailable.
document.addEventListener("DOMContentLoaded", async () => {
    const blocks = document.querySelectorAll("pre code.language-mermaid");
    if (!blocks.length) return;

    const { default: mermaid } = await import("https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs");
    mermaid.initialize({ startOnLoad: false });
    for (const [index, block] of blocks.entries()) {
        const { svg } = await mermaid.render(`architecture-diagram-${index}`, block.textContent);
        const figure = document.createElement("figure");
        figure.innerHTML = svg;
        block.closest("pre").replaceWith(figure);
    }
});
