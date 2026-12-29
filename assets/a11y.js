(function () {
  "use strict";

  const DROPDOWN_LABEL_MAP = [
    { containerId: "jurisdiction-search", labelId: "jurisdiction-search-label" },
    { containerId: "metric-toggle", labelId: "metric-toggle-label" },
    { containerId: "demo-filter", labelId: "demo-filter-label" },
    { containerId: "funding-filter", labelId: "funding-filter-label" },
    { containerId: "program-selector", labelId: "program-selector-label" },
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

  function applyDropdownLabels() {
    DROPDOWN_LABEL_MAP.forEach(({ containerId, labelId }) => {
      const labelEl = document.getElementById(labelId);
      const container = document.getElementById(containerId);
      if (!labelEl || !container) {
        return;
      }

      if (container.matches("button")) {
        setAttrIfChanged(container, "aria-labelledby", `${labelId} ${containerId}`);
      } else if (container.matches('input, [role="combobox"]')) {
        setAttrIfChanged(container, "aria-labelledby", labelId);
      }

      const controls = container.querySelectorAll('input, [role="combobox"]');
      controls.forEach((ctrl) => {
        setAttrIfChanged(ctrl, "aria-labelledby", labelId);
      });
    });

    const statusFilter = document.getElementById("status-filter");
    const statusLegend = document.getElementById("status-filter-legend");
    if (statusFilter && statusLegend) {
      setAttrIfChanged(statusFilter, "aria-labelledby", "status-filter-legend");
    }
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

  function applyA11yAttributes() {
    applyDropdownLabels();
    applyTabPanelControls();
    applyDataTableLabels();
    applyOffcanvasLabel();
  }

  function init() {
    applyA11yAttributes();
    registerTooltipEscapeDismissal();

    const observer = new MutationObserver(() => {
      applyA11yAttributes();
    });

    if (document.body) {
      observer.observe(document.body, {
        childList: true,
        subtree: true,
      });
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
