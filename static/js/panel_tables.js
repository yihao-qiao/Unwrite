(function () {
  "use strict";
  document.querySelectorAll(".has-panels table.result-table").forEach(function (table) {
    var groups = Array.prototype.slice.call(table.querySelectorAll("tr.group"));
    if (groups.length < 2) {
      return;
    }
    var rows = Array.prototype.slice.call(table.querySelectorAll("tbody tr"));
    var bar = document.createElement("div");
    bar.className = "rt-controls buttons has-addons";
    bar.setAttribute("role", "group");
    bar.setAttribute("aria-label", "Panel of the table");
    var buttons = groups.map(function (group, k) {
      var button = document.createElement("button");
      button.type = "button";
      button.className = "button is-small is-rounded";
      var title = group.textContent.trim();
      var letter = title.match(/^\(([a-z])\)/);
      button.textContent = letter ? "(" + letter[1] + ")" : String(k + 1);
      button.title = title;
      button.addEventListener("click", function () { show(k); });
      bar.appendChild(button);
      return button;
    });
    function show(k) {
      rows.forEach(function (row) {
        row.hidden = row.getAttribute("data-block") !== String(k);
      });
      buttons.forEach(function (button, i) {
        button.classList.toggle("is-dark", i === k);
        button.setAttribute("aria-pressed", i === k ? "true" : "false");
      });
    }
    table.parentNode.insertBefore(bar, table);
    show(0);
  });
})();
