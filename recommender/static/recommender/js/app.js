(() => {
  "use strict";

  const body = document.body;
  const modelStatusUrl = body.dataset.modelStatusUrl || "/api/model-status/";
  const searchUrl = body.dataset.searchUrl || "/api/search/";

  const statusPill = document.getElementById("model-status-pill");
  const statusText = document.getElementById("model-status-text");
  const loadingPanel = document.getElementById("loading-panel");
  const loadingMessage = document.getElementById("loading-message");
  const loadingPercent = document.getElementById("loading-percent");
  const loadingProgressbar = document.getElementById("loading-progressbar");
  const loadingFill = document.getElementById("loading-fill");
  const modelErrorBanner = document.getElementById("model-error-banner");
  const modelErrorDetail = document.getElementById("model-error-detail");

  const searchForm = document.getElementById("search-form");
  const movieInput = document.getElementById("movie-input");
  const submitButton = document.getElementById("search-submit");
  const autocompleteList = document.getElementById("autocomplete-list");
  const skeletonGrid = document.getElementById("skeleton-grid");
  const searchErrorAlert = document.getElementById("search-error-alert");
  const initialErrorQuery = searchErrorAlert
    ? (searchErrorAlert.dataset.errorQuery || "").trim().toLowerCase()
    : "";
  const homeUrl = body.dataset.homeUrl || "/";

  let activeIndex = -1;
  let currentSuggestions = [];
  let debounceTimer = null;
  let abortController = null;
  let pollTimer = null;

  function setSearchEnabled(enabled) {
    if (movieInput) {
      movieInput.disabled = !enabled;
    }
    if (submitButton) {
      submitButton.disabled = !enabled;
    }
  }

  function applyModelStatus(data) {
    const status = data.status || "loading";
    const progress = Math.max(0, Math.min(100, Number(data.progress || 0)));
    const movies = Number(data.movies || 0);
    const message = data.message || "Initialising recommendation engine...";

    if (statusPill) {
      statusPill.classList.remove("status-loading", "status-ready", "status-error");
      statusPill.classList.add(`status-${status}`);
    }

    if (status === "ready") {
      if (statusText) {
        statusText.textContent = `${movies.toLocaleString()} movies available`;
      }
      if (loadingPanel) {
        loadingPanel.classList.add("is-hidden");
      }
      if (modelErrorBanner) {
        modelErrorBanner.classList.add("is-hidden");
      }
      setSearchEnabled(true);
      return true;
    }

    if (status === "error") {
      if (statusText) {
        statusText.textContent = "Model unavailable";
      }
      if (loadingPanel) {
        loadingPanel.classList.add("is-hidden");
      }
      if (modelErrorBanner) {
        modelErrorBanner.classList.remove("is-hidden");
      }
      if (modelErrorDetail) {
        modelErrorDetail.textContent =
          data.error || message || "Verify MODEL_DIR configuration and server logs.";
      }
      setSearchEnabled(false);
      return true;
    }

    // Loading state
    if (statusText) {
      statusText.textContent = "Loading recommendation engine...";
    }
    if (loadingPanel) {
      loadingPanel.classList.remove("is-hidden");
    }
    if (loadingMessage) {
      loadingMessage.textContent = message;
    }
    if (loadingPercent) {
      loadingPercent.textContent = `${progress}%`;
    }
    if (loadingFill) {
      loadingFill.style.width = `${progress}%`;
    }
    if (loadingProgressbar) {
      loadingProgressbar.setAttribute("aria-valuenow", String(progress));
    }
    setSearchEnabled(false);
    return false;
  }

  async function pollModelStatus() {
    if (!statusPill && !loadingPanel) {
      return;
    }
    try {
      const response = await fetch(modelStatusUrl, {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = await response.json();
      const finished = applyModelStatus(data);
      if (!finished) {
        pollTimer = window.setTimeout(pollModelStatus, 500);
      }
    } catch {
      pollTimer = window.setTimeout(pollModelStatus, 1500);
    }
  }

  function closeAutocomplete() {
    if (!autocompleteList || !movieInput) {
      return;
    }
    autocompleteList.classList.add("is-hidden");
    autocompleteList.innerHTML = "";
    movieInput.setAttribute("aria-expanded", "false");
    movieInput.setAttribute("aria-activedescendant", "");
    activeIndex = -1;
    currentSuggestions = [];
  }

  function updateActiveOption(newIndex) {
    if (!autocompleteList || !movieInput) {
      return;
    }
    const items = autocompleteList.querySelectorAll(".autocomplete-item");
    if (!items.length) {
      activeIndex = -1;
      movieInput.setAttribute("aria-activedescendant", "");
      return;
    }
    items.forEach((el) => {
      el.classList.remove("is-active");
      el.setAttribute("aria-selected", "false");
    });

    if (newIndex < 0) {
      activeIndex = items.length - 1;
    } else if (newIndex >= items.length) {
      activeIndex = 0;
    } else {
      activeIndex = newIndex;
    }

    const activeEl = items[activeIndex];
    activeEl.classList.add("is-active");
    activeEl.setAttribute("aria-selected", "true");
    activeEl.scrollIntoView({ block: "nearest" });
    movieInput.setAttribute("aria-activedescendant", activeEl.id);
  }

  function selectSuggestion(title) {
    if (!movieInput || !searchForm) {
      return;
    }
    movieInput.value = title;
    closeAutocomplete();
    if (skeletonGrid) {
      skeletonGrid.classList.remove("is-hidden");
    }
    searchForm.submit();
  }

  function renderSuggestions(items) {
    if (!autocompleteList || !movieInput) {
      return;
    }
    autocompleteList.innerHTML = "";
    activeIndex = -1;
    currentSuggestions = items;

    if (!items.length) {
      closeAutocomplete();
      return;
    }

    items.forEach((item, index) => {
      const li = document.createElement("li");
      li.id = `ac-option-${index}`;
      li.className = "autocomplete-item";
      li.setAttribute("role", "option");
      li.setAttribute("aria-selected", "false");

      const titleSpan = document.createElement("span");
      titleSpan.className = "ac-title";
      titleSpan.textContent = item.title;

      const metaSpan = document.createElement("span");
      metaSpan.className = "ac-meta";
      const parts = [];
      if (item.year) {
        parts.push(String(item.year));
      }
      if (typeof item.rating === "number" && item.rating > 0) {
        parts.push(`${item.rating.toFixed(1)}/10`);
      }
      metaSpan.textContent = parts.join(" · ");

      li.appendChild(titleSpan);
      li.appendChild(metaSpan);

      li.addEventListener("mousedown", (event) => {
        event.preventDefault();
        selectSuggestion(item.title);
      });

      autocompleteList.appendChild(li);
    });

    autocompleteList.classList.remove("is-hidden");
    movieInput.setAttribute("aria-expanded", "true");
  }

  async function fetchSuggestions(query) {
    if (abortController) {
      abortController.abort();
    }
    abortController = new AbortController();

    try {
      const url = `${searchUrl}?q=${encodeURIComponent(query)}`;
      const response = await fetch(url, {
        headers: { Accept: "application/json" },
        signal: abortController.signal,
      });

      if (response.status === 503) {
        const data = await response.json();
        if (data.model_status) {
          applyModelStatus(data.model_status);
        }
        closeAutocomplete();
        return;
      }

      if (!response.ok) {
        closeAutocomplete();
        return;
      }

      const data = await response.json();
      renderSuggestions(Array.isArray(data.results) ? data.results : []);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      closeAutocomplete();
    }
  }

  if (movieInput && autocompleteList) {
    movieInput.addEventListener("input", () => {
      const query = movieInput.value.trim();

      // Dismiss stale "not found" / validation alerts as soon as the user clears or edits the query.
      if (searchErrorAlert && query.toLowerCase() !== initialErrorQuery) {
        searchErrorAlert.classList.add("is-hidden");
        if (query.length === 0 && window.location.search) {
          window.history.replaceState({}, "", homeUrl);
        }
      }

      window.clearTimeout(debounceTimer);
      if (query.length < 1) {
        closeAutocomplete();
        return;
      }
      debounceTimer = window.setTimeout(() => fetchSuggestions(query), 250);
    });

    movieInput.addEventListener("keydown", (event) => {
      const isOpen = !autocompleteList.classList.contains("is-hidden");
      if (event.key === "ArrowDown") {
        if (!isOpen && currentSuggestions.length) {
          autocompleteList.classList.remove("is-hidden");
          movieInput.setAttribute("aria-expanded", "true");
        }
        event.preventDefault();
        updateActiveOption(activeIndex + 1);
      } else if (event.key === "ArrowUp") {
        event.preventDefault();
        updateActiveOption(activeIndex - 1);
      } else if (event.key === "Enter") {
        if (isOpen && activeIndex >= 0 && currentSuggestions[activeIndex]) {
          event.preventDefault();
          selectSuggestion(currentSuggestions[activeIndex].title);
        }
      } else if (event.key === "Escape") {
        closeAutocomplete();
      }
    });

    document.addEventListener("click", (event) => {
      if (!event.target.closest(".combobox-wrapper")) {
        closeAutocomplete();
      }
    });
  }

  if (searchForm) {
    searchForm.addEventListener("submit", () => {
      closeAutocomplete();
      if (skeletonGrid && movieInput && movieInput.value.trim().length > 0) {
        skeletonGrid.classList.remove("is-hidden");
      }
    });
  }

  // Poll model status whenever the home view is still loading.
  const isInitialLoading =
    (statusPill && statusPill.classList.contains("status-loading")) ||
    (loadingPanel && loadingPanel.dataset.status === "loading");
  if (isInitialLoading) {
    pollTimer = window.setTimeout(pollModelStatus, 250);
  }

  window.addEventListener("beforeunload", () => {
    window.clearTimeout(debounceTimer);
    window.clearTimeout(pollTimer);
    if (abortController) {
      abortController.abort();
    }
  });
})();
