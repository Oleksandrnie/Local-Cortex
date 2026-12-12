async function copyText(value) {
  if (!value) return;
  await navigator.clipboard.writeText(value);
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export { copyText, sleep };
