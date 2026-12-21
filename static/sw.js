self.addEventListener("install", (event) => {
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(self.clients.claim());
});

self.addEventListener("fetch", (event) => {
  // Passthrough fetch (network-first by default). Keeps PWA installable.
  event.respondWith(fetch(event.request).catch(() => caches.match(event.request)));
});
