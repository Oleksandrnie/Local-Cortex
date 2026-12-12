import { readFileSync, readdirSync } from 'node:fs';

// Source-level regression tests inspect the bootstrap and every extracted module.
// Keep complete files so assertions still cover security and request scoping.
export function readFrontendSource() {
  const root = new URL('../../frontend/js/', import.meta.url);
  function collect(directory) {
    return readdirSync(directory, { withFileTypes: true })
      .sort((left, right) => left.name.localeCompare(right.name))
      .flatMap((entry) => {
        const path = new URL(entry.name, directory);
        if (entry.isDirectory()) return collect(new URL(`${entry.name}/`, directory));
        return entry.name.endsWith('.js') ? [path] : [];
      });
  }
  return collect(root).map((path) => readFileSync(path, 'utf8')).join('\n');
}

export function readFrontendCss() {
  function expand(path, stack = new Set()) {
    if (stack.has(path.href)) throw new Error(`Cyclic CSS import: ${path.href}`);
    const next = new Set([...stack, path.href]);
    return readFileSync(path, 'utf8').replace(
      /@import\s+url\(["']([^"']+)["']\)\s*;/g,
      (_statement, relative) => expand(new URL(relative, path), next),
    );
  }
  return expand(new URL('../../frontend/css/style.css', import.meta.url));
}

export function readFrontendHtml() {
  const root = new URL('../../frontend/', import.meta.url);
  const partials = new URL('partials/', root);
  function expand(path, stack = new Set()) {
    if (stack.has(path.href)) throw new Error(`Cyclic HTML include: ${path.href}`);
    const next = new Set([...stack, path.href]);
    return readFileSync(path, 'utf8').replace(
      /<!--\s*include:\s*([^\s]+)\s*-->/g,
      (_marker, relative) => {
        const included = new URL(relative, root);
        if (!included.href.startsWith(partials.href) || !included.pathname.endsWith('.html')) {
          throw new Error(`Invalid HTML include: ${relative}`);
        }
        return expand(included, next);
      },
    );
  }
  // Match server-side assembly before normalizing presentation-neutral whitespace.
  return expand(new URL('gui_html.html', root)).replace(/\s+/g, ' ');
}
