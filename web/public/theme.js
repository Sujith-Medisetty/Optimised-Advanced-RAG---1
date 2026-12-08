// apply the saved theme before first paint (no flash)
try {
  const t = localStorage.getItem("theme");
  if (t === "dark" || (t !== "light" && matchMedia("(prefers-color-scheme: dark)").matches)) document.documentElement.classList.add("dark");
} catch {}
