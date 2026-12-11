/** Bottom-center translucent toast notification helper. */

let hideTimer = null;

/**
 * Show a temporary toast notification.
 * @param {string} message
 * @param {number} [durationMs=3000]
 */
export function showToast(message, durationMs = 3000) {
  const toast = document.getElementById("toast");
  if (!toast) return;
  toast.textContent = message;
  toast.hidden = false;
  if (hideTimer) clearTimeout(hideTimer);
  hideTimer = setTimeout(() => {
    toast.hidden = true;
    hideTimer = null;
  }, durationMs);
}
