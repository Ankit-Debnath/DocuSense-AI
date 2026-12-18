const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

function createFakeElement(tagName, id = "") {
    const attrs = new Map();
    const listeners = new Map();
    const classes = new Set();
    const children = [];
    const el = {
        tagName: tagName.toUpperCase(),
        id,
        open: false,
        style: {},
        textContent: "",
        innerHTML: "",
        value: "",
        children,
        classList: {
            add: (...c) => c.forEach((x) => classes.add(x)),
            remove: (...c) => c.forEach((x) => classes.delete(x)),
            contains: (c) => classes.has(c),
        },
        setAttribute(k, v) {
            attrs.set(String(k), String(v));
        },
        getAttribute(k) {
            return attrs.has(String(k)) ? attrs.get(String(k)) : null;
        },
        removeAttribute(k) {
            attrs.delete(String(k));
        },
        addEventListener(type, fn) {
            if (!listeners.has(type)) listeners.set(type, []);
            listeners.get(type).push(fn);
        },
        dispatchEvent(evt) {
            const fns = listeners.get(evt.type) || [];
            fns.forEach((fn) => fn(evt));
        },
        querySelector(selector) {
            for (const c of children) {
                if (c._matches && c._matches(selector)) return c;
                if (c.querySelector) {
                    const nested = c.querySelector(selector);
                    if (nested) return nested;
                }
            }
            return null;
        },
        querySelectorAll(selector) {
            const matches = [];
            for (const c of children) {
                if (c._matches && c._matches(selector)) matches.push(c);
                if (c.querySelectorAll) {
                    matches.push(...c.querySelectorAll(selector));
                }
            }
            return matches;
        },
        scrollIntoView() {},
    };
    el._classes = classes;
    el._attrs = attrs;
    el._matches = (selector) => {
        if (selector.startsWith(".")) return classes.has(selector.slice(1));
        if (selector === "h1, h2") return el.tagName === "H1" || el.tagName === "H2";
        return false;
    };
    return el;
}

function setupPageDom(pagesSpec) {
    const byId = new Map();
    const accordions = [];
    const buttons = [];

    for (const spec of pagesSpec) {
        const p = spec.pageNumber;
        const acc = createFakeElement("details", `page-item-${p}`);
        acc.classList.add("page-accordion");
        acc.setAttribute("data-page", String(p));
        acc.setAttribute("data-stored", spec.storedFilename || "doc.pdf");
        acc.setAttribute("data-original", spec.originalFilename || "Doc.pdf");
        acc.setAttribute("data-has-text", "true");
        acc.open = Boolean(spec.initialOpen);

        const wrap = createFakeElement("div", `page-explanation-wrap-${p}`);
        wrap.style.display = spec.cachedText ? "block" : "none";

        const textContainer = createFakeElement("div", `page-explanation-text-${p}`);
        if (spec.cachedText) {
            const rawEl = createFakeElement("div", "");
            rawEl.classList.add("page-explanation-raw");
            rawEl.textContent = spec.cachedText;
            textContainer.children.push(rawEl);
        }

        const loading = createFakeElement("div", `page-loading-${p}`);
        loading.style.display = "none";
        const loadingSpan = createFakeElement("span", "");
        loadingSpan.textContent = `Analyzing Page ${p} and generating AI explanation...`;
        loading.children.push(loadingSpan);

        const badge = createFakeElement("span", `page-badge-${p}`);
        badge.style.display = spec.cachedText ? "inline-flex" : "none";

        const errorBox = createFakeElement("div", `page-error-${p}`);
        errorBox.style.display = "none";
        const errorMsg = createFakeElement("span", "");
        errorMsg.classList.add("error-msg");
        errorMsg.textContent = "Failed to generate explanation.";
        const retryBtn = createFakeElement("button", "");
        retryBtn.classList.add("btn-retry-explanation");
        retryBtn.setAttribute("data-page", String(p));
        retryBtn.setAttribute("data-stored", spec.storedFilename || "doc.pdf");
        retryBtn.setAttribute("data-original", spec.originalFilename || "Doc.pdf");
        retryBtn.textContent = "Retry";
        errorBox.children.push(errorMsg, retryBtn);

        const heading = createFakeElement("span", `page-heading-${p}`);
        heading.textContent = `Page ${p}`;

        byId.set(acc.id, acc);
        byId.set(wrap.id, wrap);
        byId.set(textContainer.id, textContainer);
        byId.set(loading.id, loading);
        byId.set(badge.id, badge);
        byId.set(errorBox.id, errorBox);
        byId.set(heading.id, heading);

        accordions.push(acc);
        buttons.push(retryBtn);
    }

    const csrfMeta = createFakeElement("meta");
    csrfMeta.setAttribute("content", "test-csrf-token");

    global.NodeFilter = { SHOW_TEXT: 4, FILTER_ACCEPT: 1, FILTER_REJECT: 2 };
    global.document = {
        getElementById: (id) => byId.get(id) || null,
        querySelector: (selector) => {
            if (selector === 'meta[name="csrf-token"]') return csrfMeta;
            return null;
        },
        querySelectorAll: (selector) => {
            if (selector === "details.page-accordion") return accordions;
            if (selector === ".btn-refresh-explanation, .btn-retry-explanation") return buttons;
            return [];
        },
        createElement: (tag) => createFakeElement(tag),
        createTreeWalker: () => ({ nextNode: () => null }),
    };

    global.marked = { setOptions() {}, parse: (md) => `<p>${md}</p>` };
    global.DOMPurify = { sanitize: (html) => html };

    return { byId, accordions, buttons };
}

const mainJs = require(path.resolve(__dirname, "../static/js/main.js"));

test("Frontend timeout via AbortController clears loading indicators and surfaces error", async () => {
    const { byId } = setupPageDom([{ pageNumber: 1 }]);

    global.fetch = (_url, opts) =>
        new Promise((_resolve, reject) => {
            opts.signal.addEventListener("abort", () => {
                const err = new Error("The operation was aborted");
                err.name = "AbortError";
                reject(err);
            });
        });

    const result = await mainJs.executePageExplanationRequest({
        pageNum: "1",
        storedFilename: "doc.pdf",
        originalFilename: "Doc.pdf",
        timeoutMs: 25,
    });

    assert.equal(result.success, false);
    assert.equal(byId.get("page-item-1").getAttribute("data-loading"), null);
    assert.equal(byId.get("page-loading-1").style.display, "none");
    assert.equal(byId.get("page-error-1").style.display, "flex");
    assert.match(byId.get("page-error-1").querySelector(".error-msg").textContent, /timed out/i);
});

test("Frontend handles JSON 500 and non-JSON 502 responses without stuck spinners", async () => {
    const { byId } = setupPageDom([{ pageNumber: 1 }, { pageNumber: 2 }]);

    global.fetch = async (_url, opts) => {
        const body = JSON.parse(opts.body);
        if (body.page_number === "1") {
            return {
                ok: false,
                status: 500,
                headers: { get: () => "application/json" },
                json: async () => ({ success: false, error: "Gemini temporarily busy" }),
            };
        }
        return {
            ok: false,
            status: 502,
            headers: { get: () => "text/html" },
            text: async () => "<html>Bad Gateway</html>",
        };
    };

    const res1 = await mainJs.executePageExplanationRequest({
        pageNum: "1",
        storedFilename: "doc.pdf",
        originalFilename: "Doc.pdf",
    });
    const res2 = await mainJs.executePageExplanationRequest({
        pageNum: "2",
        storedFilename: "doc.pdf",
        originalFilename: "Doc.pdf",
    });

    assert.equal(res1.success, false);
    assert.equal(res2.success, false);
    assert.equal(byId.get("page-loading-1").style.display, "none");
    assert.equal(byId.get("page-loading-2").style.display, "none");
    assert.equal(byId.get("page-item-1").getAttribute("data-loading"), null);
    assert.equal(byId.get("page-item-2").getAttribute("data-loading"), null);
    assert.equal(byId.get("page-error-1").querySelector(".error-msg").textContent, "Gemini temporarily busy");
    assert.match(byId.get("page-error-2").querySelector(".error-msg").textContent, /timed out|Retry/i);
});

test("FIFO queue enforces 5s pacing, concurrency 1, cached fast-path, and failure isolation", async () => {
    const { byId } = setupPageDom([
        { pageNumber: 1 },
        { pageNumber: 2, cachedText: "# Page 2\nCached walkthrough" },
        { pageNumber: 3 },
        { pageNumber: 4 },
    ]);

    let virtualNow = 10000;
    const sleepCalls = [];
    const executionLog = [];
    let inFlightCount = 0;
    let maxConcurrency = 0;

    const queue = mainJs.createPageExplanationQueue({
        minIntervalMs: 5000,
        nowFn: () => virtualNow,
        sleepFn: async (ms) => {
            sleepCalls.push(ms);
            virtualNow += ms;
        },
        workerFn: async (item) => {
            inFlightCount += 1;
            maxConcurrency = Math.max(maxConcurrency, inFlightCount);
            executionLog.push({ pageNum: item.pageNum, startedAt: virtualNow });
            virtualNow += 400; // simulate 400ms network duration
            inFlightCount -= 1;

            if (item.pageNum === "1") {
                return { success: false, cached: false, error: "Temporary 503" };
            }
            return { success: true, cached: false };
        },
    });

    const p1 = queue.enqueue({ pageNum: "1", storedFilename: "doc.pdf" });
    const p2 = queue.enqueue({ pageNum: "2", storedFilename: "doc.pdf" }); // cached in DOM
    const p3 = queue.enqueue({ pageNum: "3", storedFilename: "doc.pdf" });
    const p4 = queue.enqueue({ pageNum: "4", storedFilename: "doc.pdf" });

    const [r1, r2, r3, r4] = await Promise.all([p1, p2, p3, p4]);

    assert.equal(maxConcurrency, 1);
    assert.equal(r1.success, false);
    assert.equal(r2.success, true);
    assert.equal(r2.cached, true);
    assert.equal(r3.success, true);
    assert.equal(r4.success, true);

    // Cached page 2 should NOT call workerFn or wait 5000ms
    assert.deepEqual(
        executionLog.map((e) => e.pageNum),
        ["1", "3", "4"]
    );
    assert.ok(executionLog[1].startedAt - executionLog[0].startedAt >= 5000);
    assert.ok(executionLog[2].startedAt - executionLog[1].startedAt >= 5000);
    assert.deepEqual(sleepCalls, [4600, 4600]);
    assert.equal(byId.get("page-explanation-text-2").getAttribute("data-rendered"), "true");
});

test("Individual Retry recovers only selected failed page and openPageAccordion prevents duplicate toggles", async () => {
    const { byId, accordions, buttons } = setupPageDom([
        { pageNumber: 1 },
        { pageNumber: 2 },
    ]);

    const fetchedPages = [];
    global.fetch = async (_url, opts) => {
        const body = JSON.parse(opts.body);
        fetchedPages.push(body.page_number);
        if (fetchedPages.length === 1) {
            return {
                ok: false,
                status: 500,
                headers: { get: () => "application/json" },
                json: async () => ({ success: false, error: "Transient 503" }),
            };
        }
        return {
            ok: true,
            status: 200,
            headers: { get: () => "application/json" },
            json: async () => ({
                success: true,
                page_number: Number(body.page_number),
                explanation: `# Page ${body.page_number}\nRecovered explanation`,
                cached: true,
            }),
        };
    };

    mainJs.bindPageExplanationActions();

    // Open page 1 and also simulate browser's async native toggle event firing right after
    mainJs.openPageAccordion(accordions[0]);
    accordions[0].dispatchEvent({ type: "toggle" });

    // Allow initial failed request to settle
    await new Promise((r) => setTimeout(r, 30));
    assert.deepEqual(fetchedPages, ["1"]);
    assert.equal(byId.get("page-error-1").style.display, "flex");

    // Click Retry on Page 1 ONLY (respects 5s queue interval from initial failed attempt)
    buttons[0].dispatchEvent({ type: "click", preventDefault() {}, stopPropagation() {} });
    const deadline = Date.now() + 6500;
    while (fetchedPages.length < 2 && Date.now() < deadline) {
        await new Promise((r) => setTimeout(r, 100));
    }
    await new Promise((r) => setTimeout(r, 50));

    assert.deepEqual(fetchedPages, ["1", "1"]);
    assert.equal(byId.get("page-error-1").style.display, "none");
    assert.equal(byId.get("page-explanation-text-1").getAttribute("data-rendered"), "true");
    assert.equal(byId.get("page-badge-1").style.display, "inline-flex");
    // Page 2 remained completely untouched
    assert.equal(byId.get("page-loading-2").style.display, "none");
});
