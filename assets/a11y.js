(function () {
  "use strict";

  const DROPDOWN_LABEL_MAP = [
    { containerId: "jurisdiction-search", labelId: "jurisdiction-search-label" },
    { containerId: "metric-toggle", labelId: "metric-toggle-label" },
    { containerId: "state-filter", labelId: "state-filter-label" },
    { containerId: "demo-filter", labelId: "demo-filter-label" },
    { containerId: "funding-filter", labelId: "funding-filter-label" },
    { containerId: "outcome-themes-filter", labelId: "outcome-themes-filter-label" },
    { containerId: "cliff-pilot-preset", labelId: "cliff-pilot-preset-label" },
    { containerId: "cliff-state-select", labelId: "cliff-state-select-label" },
    { containerId: "cliff-household-size", labelId: "cliff-household-size-label" },
  ];

  const RANGE_SLIDER_LABEL_MAP = [
    {
      containerId: "monthly-payment-filter",
      labelId: "monthly-payment-filter-label",
      name: "Monthly Payment",
    },
    {
      containerId: "cohort-size-filter",
      labelId: "cohort-size-filter-label",
      name: "Cohort Size",
    },
    {
      containerId: "launch-year-filter",
      labelId: "launch-year-filter-label",
      name: "Launch Year",
    },
  ];

  const TAB_IDS = ["tab-1-tab", "tab-market-tab", "tab-2-tab"];
  const TAB_PANEL_IDS = ["tab-1-panel", "tab-market-panel", "tab-2-panel"];

  const PAGINATION_LABELS = [
    [".first-page", "First page"],
    [".previous-page", "Previous page"],
    [".next-page", "Next page"],
    [".last-page", "Last page"],
  ];

  function setAttrIfChanged(el, attr, value) {
    if (el && value && el.getAttribute(attr) !== value) {
      el.setAttribute(attr, value);
    }
  }

  function wireDropdownContainerLabel(container, labelId) {
    if (!container || !labelId) {
      return;
    }

    if (typeof container.matches === "function") {
      if (container.matches("button")) {
        const containerId = container.getAttribute("id") || container.id || "";
        const labelledBy = containerId ? `${labelId} ${containerId}` : labelId;
        setAttrIfChanged(container, "aria-labelledby", labelledBy);
      } else if (container.matches('input, [role="combobox"]')) {
        setAttrIfChanged(container, "aria-labelledby", labelId);
      }
    }

    if (typeof container.querySelectorAll === "function") {
      const controls = container.querySelectorAll('input, [role="combobox"]');
      controls.forEach((ctrl) => {
        setAttrIfChanged(ctrl, "aria-labelledby", labelId);
      });
    }
  }

  function isDropdownWrapperElement(el) {
    if (!el || el.nodeType !== 1) {
      return false;
    }
    if (
      typeof el.matches === "function" &&
      el.matches(".dash-dropdown, .Select, .dash-dropdown-wrapper")
    ) {
      return true;
    }
    if (typeof el.querySelector === "function") {
      return Boolean(
        el.querySelector('.Select-control, .dash-dropdown, [role="combobox"]')
      );
    }
    return false;
  }

  function applyDropdownLabels() {
    DROPDOWN_LABEL_MAP.forEach(({ containerId, labelId }) => {
      const labelEl = document.getElementById(labelId);
      const container = document.getElementById(containerId);
      if (!labelEl || !container) {
        return;
      }
      wireDropdownContainerLabel(container, labelId);
    });

    if (typeof document.querySelectorAll === "function") {
      const labels = document.querySelectorAll("label[for]");
      labels.forEach((labelEl) => {
        const targetId =
          typeof labelEl.getAttribute === "function" ? labelEl.getAttribute("for") : "";
        if (!targetId) {
          return;
        }
        const target = document.getElementById(targetId);
        if (!target || !isDropdownWrapperElement(target)) {
          return;
        }
        let labelId =
          typeof labelEl.getAttribute === "function" ? labelEl.getAttribute("id") : "";
        if (!labelId) {
          labelId = `${targetId}-label`;
          setAttrIfChanged(labelEl, "id", labelId);
        }
        wireDropdownContainerLabel(target, labelId);
      });
    }

    const statusFilter = document.getElementById("status-filter");
    const statusLegend = document.getElementById("status-filter-legend");
    if (statusFilter && statusLegend) {
      setAttrIfChanged(statusFilter, "aria-labelledby", "status-filter-legend");
    }
  }

  function applyRangeSliderLabels() {
    RANGE_SLIDER_LABEL_MAP.forEach(({ containerId, labelId, name }) => {
      const labelEl = document.getElementById(labelId);
      const container = document.getElementById(containerId);
      if (!labelEl || !container) {
        return;
      }

      setAttrIfChanged(container, "role", "group");
      setAttrIfChanged(container, "aria-labelledby", labelId);

      const handles = container.querySelectorAll('.rc-slider-handle, [role="slider"]');
      handles.forEach((handle, idx) => {
        let handleLabel;
        if (
          handle.classList.contains("rc-slider-handle-1") ||
          handle.classList.contains("dash-slider-thumb-1") ||
          idx === 0
        ) {
          handleLabel = `Minimum ${name}`;
        } else if (
          handle.classList.contains("rc-slider-handle-2") ||
          handle.classList.contains("dash-slider-thumb-2") ||
          idx === 1
        ) {
          handleLabel = `Maximum ${name}`;
        } else {
          handleLabel = `${name} handle ${idx + 1}`;
        }
        setAttrIfChanged(handle, "aria-label", handleLabel);
      });

      const minInput = container.querySelector(".dash-range-slider-min-input");
      if (minInput) {
        setAttrIfChanged(minInput, "aria-label", `Minimum ${name} value`);
      }
      const maxInput = container.querySelector(".dash-range-slider-max-input");
      if (maxInput) {
        setAttrIfChanged(maxInput, "aria-label", `Maximum ${name} value`);
      }
    });
  }

  function applyTabPanelControls() {
    const tabsContainer = document.getElementById("tabs");
    if (!tabsContainer) {
      return;
    }
    const tabLinks = tabsContainer.querySelectorAll('[role="tab"]');
    tabLinks.forEach((tabEl, idx) => {
      const panelId = TAB_PANEL_IDS[idx];
      const panelEl = panelId ? document.getElementById(panelId) : null;
      if (!panelEl) {
        return;
      }
      const tabId = TAB_IDS[idx];
      if (tabId) {
        setAttrIfChanged(tabEl, "id", tabId);
        setAttrIfChanged(panelEl, "aria-labelledby", tabId);
      }
      setAttrIfChanged(tabEl, "aria-controls", panelId);
    });
  }

  function buildColumnHeaderMap(tableContainer) {
    const headerMap = new Map();
    const headerCells = tableContainer.querySelectorAll("th.dash-header");
    headerCells.forEach((th, idx) => {
      const colId = th.getAttribute("data-dash-column");
      const nameEl = th.querySelector(".column-header-name");
      const rawText = (nameEl ? nameEl.textContent : th.textContent) || "";
      const cleanName = rawText.replace(/\s+/g, " ").trim();
      if (!cleanName) {
        return;
      }
      if (colId) {
        headerMap.set(colId, cleanName);
      }
      headerMap.set(String(idx), cleanName);
    });
    return headerMap;
  }

  function getSortDirection(sortControl) {
    if (!sortControl) {
      return "none";
    }
    const iconEl =
      typeof sortControl.querySelector === "function"
        ? sortControl.querySelector("svg, i, [data-icon]")
        : null;
    if (iconEl && typeof iconEl.getAttribute === "function") {
      const dataIcon = (iconEl.getAttribute("data-icon") || "").toLowerCase();
      if (dataIcon === "sort-up") {
        return "ascending";
      }
      if (dataIcon === "sort-down") {
        return "descending";
      }
      const iconClass = iconEl.getAttribute("class") || "";
      if (/\bfa-sort-up\b/.test(iconClass)) {
        return "ascending";
      }
      if (/\bfa-sort-down\b/.test(iconClass)) {
        return "descending";
      }
    }
    const sortClass =
      typeof sortControl.getAttribute === "function"
        ? sortControl.getAttribute("class") || ""
        : "";
    if (/\bfa-sort-up\b/.test(sortClass)) {
      return "ascending";
    }
    if (/\bfa-sort-down\b/.test(sortClass)) {
      return "descending";
    }
    return "none";
  }

  function formatSortStateLabel(sortDirection) {
    if (sortDirection === "ascending") {
      return "currently sorted ascending";
    }
    if (sortDirection === "descending") {
      return "currently sorted descending";
    }
    return "currently unsorted";
  }

  function applyDataTableLabels() {
    const tableContainer = document.getElementById("datatable-interactivity");
    if (!tableContainer) {
      return;
    }

    const headingEl = document.getElementById("directory-table-heading");
    if (headingEl) {
      const tables = tableContainer.querySelectorAll("table");
      tables.forEach((table) => {
        setAttrIfChanged(table, "aria-labelledby", "directory-table-heading");
      });
    }

    const headerMap = buildColumnHeaderMap(tableContainer);
    const headerCells = tableContainer.querySelectorAll("th.dash-header");
    headerCells.forEach((th, idx) => {
      const sortControl =
        typeof th.querySelector === "function"
          ? th.querySelector(".column-header--sort")
          : null;
      if (!sortControl) {
        return;
      }

      const colId =
        typeof th.getAttribute === "function" ? th.getAttribute("data-dash-column") : "";
      const colName =
        (colId && headerMap.get(colId)) ||
        headerMap.get(String(idx)) ||
        colId ||
        "column";

      const sortDirection = getSortDirection(sortControl);
      setAttrIfChanged(th, "aria-sort", sortDirection);
      setAttrIfChanged(sortControl, "role", "button");
      setAttrIfChanged(sortControl, "tabindex", "0");
      setAttrIfChanged(
        sortControl,
        "aria-label",
        `Sort by ${colName}, ${formatSortStateLabel(sortDirection)}`
      );

      if (typeof sortControl.querySelectorAll === "function") {
        const iconNodes = sortControl.querySelectorAll("svg, i, span");
        iconNodes.forEach((iconNode) => {
          setAttrIfChanged(iconNode, "aria-hidden", "true");
          if (iconNode.tagName && iconNode.tagName.toLowerCase() === "svg") {
            setAttrIfChanged(iconNode, "focusable", "false");
          }
        });
      }

      if (
        typeof sortControl.getAttribute === "function" &&
        sortControl.getAttribute("data-a11y-sort-bound") !== "true"
      ) {
        setAttrIfChanged(sortControl, "data-a11y-sort-bound", "true");
        if (typeof sortControl.addEventListener === "function") {
          sortControl.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " " || event.key === "Spacebar") {
              if (typeof event.preventDefault === "function") {
                event.preventDefault();
              }
              if (typeof sortControl.click === "function") {
                sortControl.click();
              }
            }
          });
          sortControl.addEventListener("click", () => {
            dirtySections.datatable = true;
            scheduleA11yFlush();
          });
        }
      }
    });
    const filterCells = tableContainer.querySelectorAll(".dash-filter");
    filterCells.forEach((cell, idx) => {
      const colId = cell.getAttribute("data-dash-column");
      const colName =
        (colId && headerMap.get(colId)) ||
        headerMap.get(String(idx)) ||
        colId ||
        "column";

      const inputs = cell.querySelectorAll("input");
      inputs.forEach((input) => {
        if (input.type === "checkbox") {
          setAttrIfChanged(
            input,
            "aria-label",
            `Case-sensitive filter for ${colName}`
          );
        } else {
          setAttrIfChanged(input, "aria-label", `Filter by ${colName}`);
        }
      });
    });

    const selectRadios = tableContainer.querySelectorAll(
      '.dash-select-cell input[type="radio"]'
    );
    selectRadios.forEach((radio, idx) => {
      const row = radio.closest("tr");
      const jurisdictionCell = row
        ? row.querySelector('td[data-dash-column="Jurisdiction"]')
        : null;
      const jurisdictionText = jurisdictionCell
        ? (jurisdictionCell.textContent || "").replace(/\s+/g, " ").trim()
        : "";
      const radioLabel = jurisdictionText
        ? `Select ${jurisdictionText}`
        : `Select row ${idx + 1}`;
      setAttrIfChanged(radio, "aria-label", radioLabel);
    });

    const currentPageInputs = tableContainer.querySelectorAll(".current-page");
    currentPageInputs.forEach((input) => {
      setAttrIfChanged(input, "aria-label", "Current page number");
    });

    PAGINATION_LABELS.forEach(([selector, label]) => {
      const btn = tableContainer.querySelector(selector);
      if (btn) {
        setAttrIfChanged(btn, "aria-label", label);
      }
    });
  }

  function applyOffcanvasLabel() {
    const offcanvas = document.getElementById("offcanvas-details");
    if (!offcanvas) {
      return;
    }
    const titleEl = offcanvas.querySelector(".offcanvas-title");
    if (titleEl) {
      setAttrIfChanged(titleEl, "id", "offcanvas-details-title");
      setAttrIfChanged(offcanvas, "aria-labelledby", "offcanvas-details-title");
    }
  }

  function dismissOpenTooltips() {
    const openTooltips = document.querySelectorAll('.tooltip.show, [role="tooltip"]');
    if (!openTooltips.length) {
      return;
    }

    const triggers = document.querySelectorAll('[data-a11y-tooltip-trigger="true"]');
    triggers.forEach((trigger) => {
      trigger.dispatchEvent(new MouseEvent("mouseout", { bubbles: true }));
      trigger.dispatchEvent(new MouseEvent("mouseleave", { bubbles: false }));
      trigger.dispatchEvent(new FocusEvent("focusout", { bubbles: true }));
      trigger.dispatchEvent(new Event("blur", { bubbles: false }));
    });

    openTooltips.forEach((tooltip) => {
      tooltip.classList.remove("show");
    });
  }

  let escapeListenerRegistered = false;

  function registerTooltipEscapeDismissal() {
    if (escapeListenerRegistered) {
      return;
    }
    escapeListenerRegistered = true;
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" || event.key === "Esc") {
        dismissOpenTooltips();
      }
    });
  }

  const IGNORED_MUTATION_SELECTOR =
    '.js-plotly-plot, .hoverlayer, svg, .tooltip, [role="tooltip"], .rc-slider-tooltip';

  const DROPDOWN_SECTION_SELECTOR = DROPDOWN_LABEL_MAP.flatMap(({ containerId, labelId }) => [
    `#${containerId}`,
    `#${labelId}`,
  ])
    .concat(["#status-filter", "#status-filter-legend"])
    .join(", ");

  const RANGE_SLIDER_SECTION_SELECTOR = RANGE_SLIDER_LABEL_MAP.flatMap(
    ({ containerId, labelId }) => [`#${containerId}`, `#${labelId}`]
  ).join(", ");

  const TABS_SECTION_SELECTOR = "#tabs";
  const TAB_PANEL_SELECTOR = TAB_PANEL_IDS.map((id) => `#${id}`).join(", ");
  const DATATABLE_SECTION_SELECTOR = "#datatable-interactivity, #directory-table-heading";
  const OFFCANVAS_SECTION_SELECTOR = "#offcanvas-details";
  const MANAGED_SECTION_SELECTOR = [
    DROPDOWN_SECTION_SELECTOR,
    RANGE_SLIDER_SECTION_SELECTOR,
    TABS_SECTION_SELECTOR,
    TAB_PANEL_SELECTOR,
    DATATABLE_SECTION_SELECTOR,
    OFFCANVAS_SECTION_SELECTOR,
  ].join(", ");

  const dirtySections = {
    dropdowns: false,
    sliders: false,
    tabs: false,
    datatable: false,
    offcanvas: false,
  };

  let scheduledFlush = false;

  function applyA11yAttributes() {
    applyDropdownLabels();
    applyRangeSliderLabels();
    applyTabPanelControls();
    applyDataTableLabels();
    applyOffcanvasLabel();
  }

  function hasDirtySections() {
    return (
      dirtySections.dropdowns ||
      dirtySections.sliders ||
      dirtySections.tabs ||
      dirtySections.datatable ||
      dirtySections.offcanvas
    );
  }

  function markAllDirty() {
    dirtySections.dropdowns = true;
    dirtySections.sliders = true;
    dirtySections.tabs = true;
    dirtySections.datatable = true;
    dirtySections.offcanvas = true;
  }

  function resolveTargetElement(node) {
    if (!node) {
      return null;
    }
    if (node.nodeType === 1) {
      return node;
    }
    if (node.parentElement) {
      return node.parentElement;
    }
    if (node.parentNode && node.parentNode.nodeType === 1) {
      return node.parentNode;
    }
    return null;
  }

  function isIgnoredMutationElement(node) {
    if (!node || node.nodeType !== 1 || typeof node.closest !== "function") {
      return false;
    }
    return Boolean(node.closest(IGNORED_MUTATION_SELECTOR));
  }

  function isOnlyIgnoredChildListNodes(record) {
    const added = record.addedNodes;
    const removed = record.removedNodes;
    const addedLen = added ? added.length : 0;
    const removedLen = removed ? removed.length : 0;
    if (addedLen === 0 && removedLen === 0) {
      return false;
    }
    for (let i = 0; i < addedLen; i += 1) {
      if (!isIgnoredMutationElement(added[i])) {
        return false;
      }
    }
    for (let i = 0; i < removedLen; i += 1) {
      if (!isIgnoredMutationElement(removed[i])) {
        return false;
      }
    }
    return true;
  }

  function markDirtyForElement(el) {
    if (!el || typeof el.closest !== "function") {
      return false;
    }
    let matched = false;
    if (el.closest(DROPDOWN_SECTION_SELECTOR)) {
      dirtySections.dropdowns = true;
      matched = true;
    }
    if (el.closest(RANGE_SLIDER_SECTION_SELECTOR)) {
      dirtySections.sliders = true;
      matched = true;
    }
    if (el.closest(TABS_SECTION_SELECTOR)) {
      dirtySections.tabs = true;
      matched = true;
    }
    if (el.closest(DATATABLE_SECTION_SELECTOR)) {
      dirtySections.datatable = true;
      matched = true;
    }
    if (el.closest(OFFCANVAS_SECTION_SELECTOR)) {
      dirtySections.offcanvas = true;
      matched = true;
    }
    return matched;
  }

  function inspectAddedNodes(addedNodes) {
    if (!addedNodes || !addedNodes.length) {
      return;
    }
    for (let i = 0; i < addedNodes.length; i += 1) {
      const node = addedNodes[i];
      if (!node || node.nodeType !== 1 || isIgnoredMutationElement(node)) {
        continue;
      }
      if (markDirtyForElement(node)) {
        continue;
      }
      if (typeof node.matches === "function" && node.matches(TAB_PANEL_SELECTOR)) {
        dirtySections.tabs = true;
      }
      if (
        typeof node.querySelector === "function" &&
        node.querySelector(MANAGED_SECTION_SELECTOR)
      ) {
        markAllDirty();
        return;
      }
    }
  }

  function flushDirtyA11yAttributes() {
    scheduledFlush = false;

    const runDropdowns = dirtySections.dropdowns;
    const runSliders = dirtySections.sliders;
    const runTabs = dirtySections.tabs;
    const runDataTable = dirtySections.datatable;
    const runOffcanvas = dirtySections.offcanvas;

    dirtySections.dropdowns = false;
    dirtySections.sliders = false;
    dirtySections.tabs = false;
    dirtySections.datatable = false;
    dirtySections.offcanvas = false;

    if (runDropdowns && runSliders && runTabs && runDataTable && runOffcanvas) {
      applyA11yAttributes();
      return;
    }
    if (runDropdowns) {
      applyDropdownLabels();
    }
    if (runSliders) {
      applyRangeSliderLabels();
    }
    if (runTabs) {
      applyTabPanelControls();
    }
    if (runDataTable) {
      applyDataTableLabels();
    }
    if (runOffcanvas) {
      applyOffcanvasLabel();
    }
  }

  function scheduleA11yFlush() {
    if (scheduledFlush || !hasDirtySections()) {
      return;
    }
    scheduledFlush = true;
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(flushDirtyA11yAttributes);
    } else if (window && typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(flushDirtyA11yAttributes);
    } else if (typeof setTimeout === "function") {
      setTimeout(flushDirtyA11yAttributes, 0);
    } else {
      flushDirtyA11yAttributes();
    }
  }

  function handleMutations(mutations) {
    if (!mutations || !mutations.length) {
      return;
    }
    for (let i = 0; i < mutations.length; i += 1) {
      const record = mutations[i];
      if (!record) {
        continue;
      }
      const targetEl = resolveTargetElement(record.target);
      if (!targetEl || isIgnoredMutationElement(targetEl)) {
        continue;
      }

      if (record.type === "characterData") {
        if (typeof targetEl.closest === "function") {
          if (targetEl.closest("#datatable-interactivity")) {
            dirtySections.datatable = true;
          }
          if (targetEl.closest("#offcanvas-details")) {
            dirtySections.offcanvas = true;
          }
        }
        continue;
      }

      if (record.type === "childList") {
        if (isOnlyIgnoredChildListNodes(record)) {
          continue;
        }
        if (!markDirtyForElement(targetEl)) {
          inspectAddedNodes(record.addedNodes);
        }
      }
    }

    scheduleA11yFlush();
  }

  function init() {
    applyA11yAttributes();
    registerTooltipEscapeDismissal();

    const observer = new MutationObserver(handleMutations);

    if (document.body) {
      observer.observe(document.body, {
        childList: true,
        subtree: true,
        characterData: true,
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }

  function buildShareableUrl(search) {
    const query = typeof search === "string" ? search : window.location.search || "";
    return `${window.location.origin}${window.location.pathname}${query}`;
  }

  async function writeTextToClipboard(text) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch (_err) {
        // Fall back to execCommand below
      }
    }
    return fallbackCopyText(text);
  }

  function fallbackCopyText(text) {
    let textarea = null;
    try {
      textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "fixed";
      textarea.style.top = "-9999px";
      textarea.style.left = "-9999px";
      document.body.appendChild(textarea);
      textarea.select();
      return (
        typeof document.execCommand === "function" &&
        Boolean(document.execCommand("copy"))
      );
    } catch (_err) {
      return false;
    } finally {
      if (textarea && textarea.parentNode) {
        textarea.parentNode.removeChild(textarea);
      }
    }
  }

  function makeIcon(className) {
    return {
      type: "I",
      namespace: "dash_html_components",
      props: {
        className,
        "aria-hidden": "true",
      },
    };
  }

  function makeCopiedPill() {
    return {
      type: "Span",
      namespace: "dash_html_components",
      props: {
        className:
          "d-inline-flex align-items-center gap-1 px-2 py-1 rounded bg-success-subtle text-success-emphasis border border-success-subtle small fw-semibold",
        children: [makeIcon("bi bi-check-circle-fill me-1"), "Link copied"],
      },
    };
  }

  function makeCopyErrorPill() {
    return {
      type: "Span",
      namespace: "dash_html_components",
      props: {
        className:
          "d-inline-flex align-items-center gap-1 px-2 py-1 rounded bg-danger-subtle text-danger-emphasis border border-danger-subtle small fw-semibold",
        children: [
          makeIcon("bi bi-exclamation-triangle-fill me-1"),
          "Copy failed — copy from address bar",
        ],
      },
    };
  }

  function getTriggeredPropId() {
    const ctx = window.dash_clientside && window.dash_clientside.callback_context;
    if (!ctx || !Array.isArray(ctx.triggered) || !ctx.triggered.length) {
      return "";
    }
    return String(ctx.triggered[0].prop_id || "");
  }

  window.dash_clientside = window.dash_clientside || {};
  window.dash_clientside.gbiUrl = {
    copyViewLink: async function (nClicks, search) {
      const noUpdate = window.dash_clientside.no_update;
      const triggered = getTriggeredPropId();
      const defaultChildren = [makeIcon("bi bi-link-45deg me-1"), "Copy View Link"];

      if (triggered === "copy-view-link-btn.n_clicks" && nClicks) {
        const shareUrl = buildShareableUrl(search);
        const copied = await writeTextToClipboard(shareUrl);
        if (copied) {
          return [
            [makeIcon("bi bi-check2 me-1"), "Link copied"],
            "Copied shareable view link to clipboard.",
          ];
        }
        return [
          [makeIcon("bi bi-exclamation-triangle me-1"), "Copy failed — use address bar"],
          "Unable to copy shareable view link automatically. Copy the URL from your browser address bar.",
        ];
      }

      if (triggered === "url.search") {
        return [defaultChildren, noUpdate];
      }

      return [noUpdate, noUpdate];
    },

    copyPilotLink: async function (nClicks, activeJurisdiction, isOpen, search) {
      const noUpdate = window.dash_clientside.no_update;
      const triggered = getTriggeredPropId();
      const defaultChildren = [makeIcon("bi bi-link-45deg me-1"), "Copy Pilot Link"];

      if (triggered === "copy-pilot-link-btn.n_clicks" && nClicks) {
        const shareUrl = buildShareableUrl(search);
        const copied = await writeTextToClipboard(shareUrl);
        const pilotLabel =
          typeof activeJurisdiction === "string" && activeJurisdiction.trim()
            ? activeJurisdiction.trim()
            : "selected pilot";
        if (copied) {
          return [
            [makeIcon("bi bi-check2 me-1"), "Link copied"],
            makeCopiedPill(),
            `Copied shareable link for ${pilotLabel} to clipboard.`,
          ];
        }
        return [
          [makeIcon("bi bi-exclamation-triangle me-1"), "Copy failed"],
          makeCopyErrorPill(),
          `Unable to copy shareable link for ${pilotLabel} automatically. Copy the URL from your browser address bar.`,
        ];
      }

      if (
        triggered === "active-jurisdiction-store.data" ||
        triggered === "offcanvas-details.is_open" ||
        triggered === "url.search"
      ) {
        return [defaultChildren, null, noUpdate];
      }

      return [noUpdate, noUpdate, noUpdate];
    },

    copyComparisonLink: async function (nClicks, pinnedPilots, isOpen, search) {
      const noUpdate = window.dash_clientside.no_update;
      const triggered = getTriggeredPropId();
      const defaultChildren = [makeIcon("bi bi-link-45deg me-1"), "Copy Comparison Link"];

      if (triggered === "copy-comparison-link-btn.n_clicks" && nClicks) {
        const shareUrl = buildShareableUrl(search);
        const copied = await writeTextToClipboard(shareUrl);
        const count = Array.isArray(pinnedPilots) ? pinnedPilots.length : 0;
        if (copied) {
          const msg =
            count > 0
              ? `Copied shareable comparison link for ${count} pinned pilots to clipboard.`
              : "Copied shareable comparison link to clipboard.";
          return [
            [makeIcon("bi bi-check2 me-1"), "Link copied"],
            makeCopiedPill(),
            msg,
          ];
        }
        const errMsg =
          count > 0
            ? `Unable to copy shareable comparison link for ${count} pinned pilots automatically. Copy the URL from your browser address bar.`
            : "Unable to copy shareable comparison link automatically. Copy the URL from your browser address bar.";
        return [
          [makeIcon("bi bi-exclamation-triangle me-1"), "Copy failed"],
          makeCopyErrorPill(),
          errMsg,
        ];
      }

      if (
        triggered === "pinned-pilots-store.data" ||
        triggered === "comparison-modal.is_open" ||
        triggered === "url.search"
      ) {
        return [defaultChildren, null, noUpdate];
      }

      return [noUpdate, noUpdate, noUpdate];
    },

    copyBudgetSummary: async function (nClicks, summaryText, isOpen) {
      const noUpdate = window.dash_clientside.no_update;
      const triggered = getTriggeredPropId();
      const defaultChildren = [makeIcon("bi bi-clipboard me-1"), "Copy Budget Summary"];

      if (triggered === "copy-budget-summary-btn.n_clicks" && nClicks) {
        const text = typeof summaryText === "string" ? summaryText.trim() : "";
        if (!text) {
          return [
            [makeIcon("bi bi-exclamation-triangle me-1"), "Enter valid inputs"],
            makeCopyErrorPill(),
            "Enter positive cohort, payment, and duration values before copying the budget summary.",
          ];
        }
        const copied = await writeTextToClipboard(text);
        if (copied) {
          return [
            [makeIcon("bi bi-check2 me-1"), "Summary copied"],
            makeCopiedPill(),
            "Copied pilot budget summary to clipboard.",
          ];
        }
        return [
          [makeIcon("bi bi-exclamation-triangle me-1"), "Copy failed"],
          makeCopyErrorPill(),
          "Unable to copy pilot budget summary automatically.",
        ];
      }

      if (
        triggered === "budget-summary-text-store.data" ||
        triggered === "offcanvas-details.is_open"
      ) {
        return [defaultChildren, null, noUpdate];
      }

      return [noUpdate, noUpdate, noUpdate];
    },
  };
})();
