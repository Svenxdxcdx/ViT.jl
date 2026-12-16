// Keep the Markdown source readable if the diagram renderer is unavailable.
document.addEventListener("DOMContentLoaded", async () => {
    const block = document.querySelector("pre code.language-mermaid");
    if (!block) return;

    const { default: mermaid } = await import("https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs");
    mermaid.initialize({ startOnLoad: false });
    const { svg } = await mermaid.render("architecture-diagram", block.textContent);
    const figure = document.createElement("figure");
    figure.innerHTML = svg;
    block.closest("pre").replaceWith(figure);
});
