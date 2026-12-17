(function () {
    try {
        var savedTheme = localStorage.getItem("docusense_theme");
        var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        var theme = (savedTheme === "dark" || (!savedTheme && prefersDark)) ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", theme);
    } catch (_) {
        document.documentElement.setAttribute("data-theme", "light");
    }
})();
