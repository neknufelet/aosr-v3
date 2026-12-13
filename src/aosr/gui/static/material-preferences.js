"use strict";

window.materialPreferences = (() => {
  let state = {favorites: [], recent: [], groups: {}};
  let pending = Promise.resolve();
  let started = false;
  function request(change) {
    const run = async () => {
      const options = change ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(change)} : {};
      const response = await fetch("/api/material-preferences", options);
      const data = await response.json();
      if (!response.ok) throw new Error(data.error);
      state = data;
      document.dispatchEvent(new Event("material-preferences"));
      return data;
    };
    const result = pending.then(run);
    pending = result.catch(() => {});
    return result;
  }
  function load() {
    started = true;
    return request().catch(error => {
      document.dispatchEvent(new CustomEvent("material-preferences-error", {detail: error.message}));
    });
  }
  function paintStar(button) {
    const active = state.favorites.includes(button.dataset.favorite);
    button.textContent = active ? "★" : "☆";
    button.setAttribute("aria-pressed", String(active));
  }
  function star(entry) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "material-star";
    button.dataset.favorite = entry.id;
    button.setAttribute("aria-label", `收藏 ${entry.label}`);
    button.title = "收藏";
    paintStar(button);
    button.onclick = async () => {
      const enabled = button.getAttribute("aria-pressed") !== "true";
      button.disabled = true;
      try {
        await request({action: "favorite", id: entry.id, enabled});
      } catch (error) {
        document.dispatchEvent(new CustomEvent("material-preferences-error", {detail: error.message}));
      } finally {
        button.disabled = false;
      }
    };
    return button;
  }
  document.addEventListener("material-preferences", () => {
    document.querySelectorAll(".material-star").forEach(paintStar);
  });
  window.addEventListener("focus", () => { if (started) load(); });
  return {load, request, star, current: () => state};
})();
