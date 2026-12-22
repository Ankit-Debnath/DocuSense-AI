// PDF Analyzer GenAI - Frontend Script
// Handles Markdown report rendering, Q&A conversation formatting, math notation, page navigation, and UI loading states

/**
 * Safely escapes HTML special characters into text entities.
 */
function escapeHtml(str) {
    const div = document.createElement("div");
    div.textContent = str;
    return div.innerHTML;
}

/**
 * Retrieves the active CSRF token from page meta tag or form input.
 */
function getCSRFToken() {
    const meta = document.querySelector('meta[name="csrf-token"]');
    if (meta && meta.getAttribute("content")) {
        return meta.getAttribute("content").trim();
    }
    const input = document.querySelector('input[name="csrf_token"]');
    if (input && input.value) {
        return input.value.trim();
    }
    return "";
}

/**
 * Fetches a fresh CSRF token from the server and updates DOM elements.
 */
async function refreshCSRFToken() {
    try {
        const res = await fetch("/csrf-token", {
            headers: {
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json"
            }
        });
        if (res.ok) {
            const data = await res.json();
            if (data.success && data.csrf_token) {
                const newToken = data.csrf_token;
                const meta = document.querySelector('meta[name="csrf-token"]');
                if (meta) meta.setAttribute("content", newToken);
                document.querySelectorAll('input[name="csrf_token"]').forEach(el => {
                    el.value = newToken;
                });
                return newToken;
            }
        }
    } catch (e) {
        console.warn("Could not refresh CSRF token automatically:", e);
    }
    return null;
}

/**
 * Transforms raw Markdown into sanitized, safe HTML.
 * Stashes LaTeX mathematical notation to prevent parser mangling, parses GFM,
 * enhances page citation tags into interactive pills, and sanitizes via DOMPurify.
 * If DOMPurify is unavailable, fails closed by returning escaped plain text.
 */
function formatMarkdownToSafeHtml(rawMarkdown, isVerified = true) {
    const text = (rawMarkdown || "").trim();
    if (!text) return "";

    // Fail-closed security guard:
    // If DOMPurify is not available, never attempt regex HTML sanitization.
    // Display content as safely escaped plain text instead of injecting raw HTML.
    if (typeof DOMPurify === "undefined" || typeof DOMPurify.sanitize !== "function") {
        console.warn("DOMPurify sanitizer is unavailable. Failing closed to escaped plain text for security.");
        return `<pre class="plain-text-fallback">${escapeHtml(text)}</pre>`;
    }

    // A. Mathematical Expression Stashing
    const mathBlocks = [];
    let processed = text;

    // 1. Display math $$ ... $$
    processed = processed.replace(/\$\$([\s\S]+?)\$\$/g, (match, math) => {
        const id = `%%MATH_BLOCK_${mathBlocks.length}%%`;
        mathBlocks.push({ id, math: `$$${math}$$` });
        return id;
    });

    // 2. Display math \[ ... \]
    processed = processed.replace(/\\\[([\s\S]+?)\\\]/g, (match, math) => {
        const id = `%%MATH_BLOCK_${mathBlocks.length}%%`;
        mathBlocks.push({ id, math: `\\[${math}\\]` });
        return id;
    });

    // 3. Inline math $ ... $ (ignoring pure currency like $10 or $25.50)
    processed = processed.replace(/(^|[^\$])\$([^\s\$][^\$\n]*?[^\s\$]|[^\s\$])\$(?!\$)/g, (match, prefix, math) => {
        if (/^\s*\d+(?:\.\d+)?\s*$/.test(math)) {
            return match;
        }
        const id = `%%MATH_INLINE_${mathBlocks.length}%%`;
        mathBlocks.push({ id, math: `$${math}$` });
        return `${prefix}${id}`;
    });

    // 4. Inline math \( ... \)
    processed = processed.replace(/\\\(([\s\S]+?)\\\)/g, (match, math) => {
        const id = `%%MATH_INLINE_${mathBlocks.length}%%`;
        mathBlocks.push({ id, math: `\\(${math}\\)` });
        return id;
    });

    // B. Convert Markdown to HTML using Marked.js
    let rawHtml = "";
    if (typeof marked !== "undefined" && typeof marked.parse === "function") {
        marked.setOptions({
            gfm: true,
            breaks: true,
            pedantic: false
        });
        rawHtml = marked.parse(processed);
    } else {
        rawHtml = escapeHtml(processed);
    }

    // C. Restore Protected Mathematical Formulas
    for (const item of mathBlocks) {
        rawHtml = rawHtml.replace(item.id, item.math);
    }

    // D. Enhance Page Citations [Page X], [Pages X–Y], [Pages X-Y] into interactive jump pills
    const pillClass = isVerified ? "page-citation-pill" : "page-citation-pill page-citation-pill-unverified";
    const pillSuffix = isVerified ? "" : " (Unverified citation)";
    rawHtml = rawHtml.replace(/\[Pages?\s+(\d+)\s*[–-]\s*(\d+)\]/gi, `<button type="button" class="${pillClass}" data-page="$1" title="Jump to Pages $1–$2${pillSuffix}">Pages $1–$2</button>`);
    rawHtml = rawHtml.replace(/\[Pages?\s+(\d+)\s*,\s*(\d+)\]/gi, `<button type="button" class="${pillClass}" data-page="$1" title="Jump to Page $1${pillSuffix}">Page $1</button>, <button type="button" class="${pillClass}" data-page="$2" title="Jump to Page $2${pillSuffix}">Page $2</button>`);
    rawHtml = rawHtml.replace(/\[Pages?\s+(\d+)\]/gi, `<button type="button" class="${pillClass}" data-page="$1" title="Jump to Page $1${pillSuffix}">Page $1</button>`);

    // E. Sanitize with DOMPurify to guarantee XSS prevention
    const cleanHtml = DOMPurify.sanitize(rawHtml, {
        ALLOWED_TAGS: [
            'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'p', 'br', 'hr',
            'ul', 'ol', 'li',
            'strong', 'b', 'em', 'i', 's', 'del', 'mark',
            'blockquote', 'pre', 'code',
            'table', 'thead', 'tbody', 'tr', 'th', 'td',
            'a', 'span', 'div', 'button'
        ],
        ALLOWED_ATTR: ['href', 'target', 'rel', 'class', 'id', 'title', 'type', 'data-page', 'data-citation-status'],
        FORBID_TAGS: ['script', 'style', 'iframe', 'frame', 'object', 'embed', 'form', 'input'],
        FORBID_ATTR: ['onerror', 'onload', 'onclick', 'onmouseover', 'onfocus', 'onblur', 'style']
    });

    // Wrap tables in responsive scroll wrapper
    return cleanHtml.replace(/<table>/gi, '<div class="table-wrapper"><table>').replace(/<\/table>/gi, '</table></div>');
}

/**
 * Applies KaTeX mathematical formatting to an element.
 */
function applyMathRendering(element) {
    if (typeof renderMathInElement === "function") {
        try {
            renderMathInElement(element, {
                delimiters: [
                    { left: "$$", right: "$$", display: true },
                    { left: "$", right: "$", display: false },
                    { left: "\\[", right: "\\]", display: true },
                    { left: "\\(", right: "\\)", display: false }
                ],
                throwOnError: false
            });
        } catch (err) {
            console.warn("KaTeX render error:", err);
        }
    } else {
        wrapFallbackMath(element);
    }
}

/**
 * Attaches interactive click-to-jump handlers to all page citation pills.
 */
function bindCitationPills() {
    document.querySelectorAll(".page-citation-pill").forEach(pill => {
        if (pill.getAttribute("data-bound") === "true") return;
        pill.setAttribute("data-bound", "true");

        pill.addEventListener("click", (e) => {
            e.preventDefault();
            const pageNum = pill.getAttribute("data-page");
            if (!pageNum) return;

            const pageAccordion = document.getElementById(`page-item-${pageNum}`);
            if (pageAccordion) {
                openPageAccordion(pageAccordion);
                pageAccordion.scrollIntoView({ behavior: "smooth", block: "center" });

                pageAccordion.classList.add("page-accordion-highlight");
                setTimeout(() => {
                    pageAccordion.classList.remove("page-accordion-highlight");
                }, 2000);
            }
        });
    });
}

/**
 * Renders the AI Document Summary report.
 */
function renderMarkdownSummary() {
    const rawContainer = document.getElementById("summary-raw-content");
    const formattedContainer = document.getElementById("formatted-summary");

    if (!rawContainer || !formattedContainer) return;

    const rawMarkdown = (rawContainer.textContent || "").trim();
    if (!rawMarkdown) return;

    if (formattedContainer.getAttribute("data-rendered") === "true" && typeof marked !== "undefined") {
        return;
    }

    const cleanHtml = formatMarkdownToSafeHtml(rawMarkdown);
    formattedContainer.innerHTML = cleanHtml;
    formattedContainer.setAttribute("data-rendered", "true");

    applyMathRendering(formattedContainer);
    enhanceDocumentSections(formattedContainer);
    bindCitationPills();
}

/**
 * Renders all AI answers in the Document Q&A conversation thread.
 */
function renderMarkdownQAAnswers() {
    document.querySelectorAll(".qa-answer-markdown").forEach(container => {
        if (container.getAttribute("data-rendered") === "true" && typeof marked !== "undefined") {
            return;
        }

        const rawElement = container.querySelector(".qa-raw-text");
        const formattedElement = container.querySelector(".qa-formatted-answer");

        if (!rawElement || !formattedElement) return;

        const rawText = (rawElement.textContent || "").trim();
        if (!rawText) return;

        // Turn-specific citation verification status: defaults to unverified unless explicitly 'verified'
        const citStatus = container.getAttribute("data-citation-status") || "not_applicable";
        const isVerified = (citStatus === "verified");

        const cleanHtml = formatMarkdownToSafeHtml(rawText, isVerified);
        formattedElement.innerHTML = cleanHtml;
        container.setAttribute("data-rendered", "true");

        applyMathRendering(formattedElement);
        enhanceQADirectAnswers(formattedElement);
    });

    bindCitationPills();
}

/**
 * Master render function for all AI Markdown sections.
 */
function renderAllContent() {
    renderMarkdownSummary();
    renderMarkdownQAAnswers();
    renderPageExplanations();
}

/**
 * Renders all AI page walkthrough explanations present in the DOM.
 */
function renderPageExplanations() {
    document.querySelectorAll(".page-explanation-content").forEach(container => {
        if (container.getAttribute("data-rendered") === "true" && typeof marked !== "undefined") {
            return;
        }

        const rawElement = container.querySelector(".page-explanation-raw");
        if (!rawElement) return;

        const rawText = (rawElement.textContent || "").trim();
        if (!rawText) return;

        const cleanHtml = formatMarkdownToSafeHtml(rawText);
        container.innerHTML = cleanHtml;
        container.setAttribute("data-rendered", "true");

        applyMathRendering(container);
        enhanceDocumentSections(container);
        bindCitationPills();

        // Update page heading title if a descriptive title exists in explanation
        const h1 = container.querySelector("h1, h2");
        if (h1) {
            const pageIdMatch = container.id.match(/page-explanation-text-(\d+)/);
            if (pageIdMatch) {
                const pageNum = pageIdMatch[1];
                const headingEl = document.getElementById(`page-heading-${pageNum}`);
                if (headingEl) {
                    const cleanTitle = h1.textContent.trim();
                    if (cleanTitle) {
                        headingEl.textContent = cleanTitle;
                    }
                }
            }
        }
    });
}

const EXPLAIN_MIN_INTERVAL_MS = 5000;
const EXPLAIN_FETCH_TIMEOUT_MS = 58000;
const EXPLAIN_MAX_QUEUE_SIZE = 100;

/**
 * Updates the visual loading indicator for a page accordion.
 */
function setPageLoadingState(pageNum, isVisible, statusText) {
    const loading = document.getElementById(`page-loading-${pageNum}`);
    if (!loading) return;
    const textEl = loading.querySelector("span");
    if (textEl) {
        textEl.textContent = statusText || `Analyzing Page ${pageNum} and generating AI explanation...`;
    }
    loading.style.display = isVisible ? "flex" : "none";
}

/**
 * Displays an actionable inline error state for a single page accordion.
 */
function showPageExplanationError(pageNum, errMsg) {
    const errorBox = document.getElementById(`page-error-${pageNum}`);
    if (errorBox) {
        const msgEl = errorBox.querySelector(".error-msg");
        if (msgEl) msgEl.textContent = errMsg;
        errorBox.style.display = "flex";
    } else if (typeof alert === "function") {
        alert(errMsg);
    }
}

/**
 * Renders an already-loaded server-cached page explanation from the DOM immediately
 * without placing the page in the Gemini generation queue.
 * Returns true if cached content was present and rendered.
 */
function renderCachedPageExplanationIfPresent(pageNum) {
    const textContainer = document.getElementById(`page-explanation-text-${pageNum}`);
    if (!textContainer) return false;

    const wrap = document.getElementById(`page-explanation-wrap-${pageNum}`);
    const badge = document.getElementById(`page-badge-${pageNum}`);
    const errorBox = document.getElementById(`page-error-${pageNum}`);

    if (textContainer.getAttribute("data-rendered") === "true") {
        if (wrap) wrap.style.display = "block";
        if (errorBox) errorBox.style.display = "none";
        return true;
    }

    const rawElement = textContainer.querySelector(".page-explanation-raw");
    if (rawElement && (rawElement.textContent || "").trim()) {
        const cleanHtml = formatMarkdownToSafeHtml(rawElement.textContent.trim());
        textContainer.innerHTML = cleanHtml;
        textContainer.setAttribute("data-rendered", "true");
        applyMathRendering(textContainer);
        enhanceDocumentSections(textContainer);
        bindCitationPills();

        if (wrap) {
            wrap.style.display = "block";
            wrap.style.opacity = "1";
        }
        if (errorBox) errorBox.style.display = "none";
        if (badge) badge.style.display = "inline-flex";

        const h1 = textContainer.querySelector("h1, h2");
        const headingEl = document.getElementById(`page-heading-${pageNum}`);
        if (h1 && headingEl) {
            headingEl.textContent = h1.textContent.trim();
        }
        return true;
    }

    return false;
}

/**
 * Executes a single /explain-page network request with AbortController timeout and
 * resilient JSON/non-JSON response handling. Always clears loading indicators in finally.
 */
async function executePageExplanationRequest({
    pageNum,
    storedFilename,
    originalFilename,
    isRegenerate = false,
    timeoutMs = EXPLAIN_FETCH_TIMEOUT_MS,
}) {
    if (!pageNum || !storedFilename) {
        return { success: false, cached: false, error: "Missing page reference." };
    }

    const accordion = document.getElementById(`page-item-${pageNum}`);
    if (!accordion) {
        return { success: false, cached: false, error: "Page container not found." };
    }

    const wrap = document.getElementById(`page-explanation-wrap-${pageNum}`);
    const textContainer = document.getElementById(`page-explanation-text-${pageNum}`);
    const badge = document.getElementById(`page-badge-${pageNum}`);
    const errorBox = document.getElementById(`page-error-${pageNum}`);

    if (!isRegenerate && renderCachedPageExplanationIfPresent(pageNum)) {
        accordion.removeAttribute("data-loading");
        accordion.removeAttribute("data-queued");
        setPageLoadingState(pageNum, false);
        return { success: true, cached: true };
    }

    accordion.setAttribute("data-loading", "true");
    if (errorBox) errorBox.style.display = "none";
    setPageLoadingState(pageNum, true, `Analyzing Page ${pageNum} and generating AI explanation...`);
    if (wrap && isRegenerate) wrap.style.opacity = "0.5";

    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const effectiveTimeout = Number(timeoutMs) > 0 ? Number(timeoutMs) : EXPLAIN_FETCH_TIMEOUT_MS;
    const timeoutId = controller ? setTimeout(() => controller.abort(), effectiveTimeout) : null;

    try {
        let csrfToken = getCSRFToken();

        const requestPayload = {
            csrf_token: csrfToken,
            stored_filename: storedFilename,
            original_filename: originalFilename || storedFilename,
            page_number: pageNum
        };
        if (isRegenerate) {
            requestPayload.regenerate = true;
        }

        const performExplainRequest = async (tokenToUse) => {
            requestPayload.csrf_token = tokenToUse;
            const fetchOptions = {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                    "X-CSRFToken": tokenToUse,
                    "X-Requested-With": "XMLHttpRequest",
                    "Accept": "application/json"
                },
                body: JSON.stringify(requestPayload)
            };
            if (controller) {
                fetchOptions.signal = controller.signal;
            }
            return await fetch("/explain-page", fetchOptions);
        };

        let response = await performExplainRequest(csrfToken);

        // Handle token expiration: attempt automatic CSRF token refresh and single retry
        if (response.status === 400) {
            let peekData = null;
            const contentType = (response.headers && response.headers.get("content-type")) || "";
            if (contentType.includes("application/json")) {
                try {
                    peekData = await response.clone().json();
                } catch (_) {}
            }
            if (!contentType.includes("application/json") || peekData?.csrf_expired || (peekData?.error && peekData.error.toLowerCase().includes("csrf"))) {
                const freshToken = await refreshCSRFToken();
                if (freshToken) {
                    csrfToken = freshToken;
                    response = await performExplainRequest(freshToken);
                }
            }
        }

        let data = null;
        const finalContentType = (response.headers && response.headers.get("content-type")) || "";
        if (finalContentType.includes("application/json")) {
            try {
                data = await response.json();
            } catch (jsonErr) {
                console.warn("Malformed JSON response from /explain-page:", jsonErr);
                throw new Error("Server returned an incomplete JSON response. Please click Retry.");
            }
        } else {
            const textResponse = typeof response.text === "function" ? await response.text() : "";
            console.warn("Unexpected non-JSON response from /explain-page:", textResponse.slice(0, 150));
            if (response.status === 400) {
                throw new Error("Security token expired. Please refresh the page.");
            }
            if (response.status === 401 || response.status === 403) {
                throw new Error("Your session has expired. Please sign in again and retry.");
            }
            if (response.status === 429) {
                throw new Error("Too many explanation requests right now. Please wait a moment and click Retry.");
            }
            if (response.status === 502 || response.status === 503 || response.status === 504) {
                throw new Error("The server or AI service temporarily timed out. Please click Retry.");
            }
            throw new Error("Server returned an invalid response. Please click Retry.");
        }

        if (response.ok && data && data.success && data.explanation) {
            if (textContainer) {
                const cleanHtml = formatMarkdownToSafeHtml(data.explanation);
                textContainer.innerHTML = cleanHtml;
                textContainer.setAttribute("data-rendered", "true");

                applyMathRendering(textContainer);
                enhanceDocumentSections(textContainer);
                bindCitationPills();

                const h1 = textContainer.querySelector("h1, h2");
                const headingEl = document.getElementById(`page-heading-${pageNum}`);
                if (h1 && headingEl) {
                    headingEl.textContent = h1.textContent.trim();
                }
            }

            if (wrap) {
                wrap.style.display = "block";
                wrap.style.opacity = "1";
            }

            if (errorBox) {
                errorBox.style.display = "none";
            }

            if (badge) {
                badge.style.display = "inline-flex";
            }

            return { success: true, cached: Boolean(data.cached) };
        }

        const errMsg = (data && data.error) || "Failed to generate explanation for this page.";
        showPageExplanationError(pageNum, errMsg);
        return { success: false, cached: false, error: errMsg };
    } catch (err) {
        console.error("Page explanation request failed:", err);
        let errMsg;
        if (err && err.name === "AbortError") {
            errMsg = "Explanation request timed out. Please click Retry to try this page again.";
        } else if (err && err.message && !err.message.includes("fetch") && !err.message.includes("JSON")) {
            errMsg = err.message;
        } else {
            errMsg = "An error occurred while communicating with the server. Please check your connection or retry.";
        }
        showPageExplanationError(pageNum, errMsg);
        return { success: false, cached: false, error: errMsg };
    } finally {
        if (timeoutId !== null) clearTimeout(timeoutId);
        setPageLoadingState(pageNum, false);
        if (wrap) wrap.style.opacity = "1";
        accordion.removeAttribute("data-loading");
        accordion.removeAttribute("data-queued");
    }
}

/**
 * Creates a bounded FIFO queue (concurrency 1) that paces newly initiated Gemini
 * generation requests by at least minIntervalMs (5s default) while letting
 * failed pages settle independently without blocking subsequent queued pages.
 */
function createPageExplanationQueue(options = {}) {
    const minIntervalMs = Number.isFinite(options.minIntervalMs) ? options.minIntervalMs : EXPLAIN_MIN_INTERVAL_MS;
    const maxQueueSize = Number.isFinite(options.maxQueueSize) ? options.maxQueueSize : EXPLAIN_MAX_QUEUE_SIZE;
    const nowFn = typeof options.nowFn === "function" ? options.nowFn : () => Date.now();
    const sleepFn = typeof options.sleepFn === "function" ? options.sleepFn : (ms) => new Promise((resolve) => setTimeout(resolve, ms));
    const workerFn = typeof options.workerFn === "function" ? options.workerFn : executePageExplanationRequest;

    const pendingQueue = [];
    let activeKey = null;
    let activePromise = null;
    let isDraining = false;
    let lastGenerationStartedAt = 0;

    async function drain() {
        if (isDraining) return;
        isDraining = true;

        try {
            while (pendingQueue.length > 0) {
                const item = pendingQueue.shift();
                const accordion = typeof document !== "undefined" ? document.getElementById(`page-item-${item.pageNum}`) : null;
                if (accordion) {
                    accordion.removeAttribute("data-queued");
                }

                // Fast-path cached DOM explanations without consuming the 5-second generation interval
                if (!item.isRegenerate && typeof document !== "undefined" && renderCachedPageExplanationIfPresent(item.pageNum)) {
                    setPageLoadingState(item.pageNum, false);
                    item.resolve({ success: true, cached: true });
                    continue;
                }

                const prevStartedAt = lastGenerationStartedAt;
                if (lastGenerationStartedAt > 0 && minIntervalMs > 0) {
                    const elapsed = nowFn() - lastGenerationStartedAt;
                    const waitMs = minIntervalMs - elapsed;
                    if (waitMs > 0) {
                        setPageLoadingState(
                            item.pageNum,
                            true,
                            `Waiting to analyze Page ${item.pageNum} (pacing AI requests)...`
                        );
                        await sleepFn(waitMs);
                    }
                }

                activeKey = item.key;
                activePromise = item.promise;
                const attemptStartedAt = nowFn();
                lastGenerationStartedAt = attemptStartedAt;

                try {
                    const outcome = await workerFn({
                        pageNum: item.pageNum,
                        storedFilename: item.storedFilename,
                        originalFilename: item.originalFilename,
                        isRegenerate: item.isRegenerate,
                        timeoutMs: item.timeoutMs
                    });
                    // Server-side cache hits should not force subsequent pages to wait 5 seconds
                    if (outcome && outcome.cached === true) {
                        lastGenerationStartedAt = prevStartedAt;
                    }
                    item.resolve(outcome || { success: false, cached: false });
                } catch (workerErr) {
                    item.resolve({ success: false, cached: false, error: workerErr ? workerErr.message : "Failed" });
                } finally {
                    activeKey = null;
                    activePromise = null;
                }
            }
        } finally {
            isDraining = false;
        }
    }

    function enqueue({ pageNum, storedFilename, originalFilename, isRegenerate = false, timeoutMs = EXPLAIN_FETCH_TIMEOUT_MS }) {
        if (!pageNum || !storedFilename) {
            return Promise.resolve({ success: false, cached: false, error: "Missing page reference." });
        }

        const key = `${storedFilename}::${pageNum}`;

        // Avoid duplicate queued requests for an already active or queued page
        if (activeKey === key && !isRegenerate && activePromise) {
            return activePromise;
        }

        const existingQueued = pendingQueue.find((q) => q.key === key);
        if (existingQueued) {
            if (isRegenerate) {
                existingQueued.isRegenerate = true;
            }
            return existingQueued.promise;
        }

        if (pendingQueue.length >= maxQueueSize) {
            const errMsg = "Explanation queue limit reached. Please retry individual pages after current requests finish.";
            if (typeof document !== "undefined") {
                setPageLoadingState(pageNum, false);
                showPageExplanationError(pageNum, errMsg);
            }
            return Promise.resolve({ success: false, cached: false, error: errMsg });
        }

        let resolveFn;
        const promise = new Promise((resolve) => {
            resolveFn = resolve;
        });

        pendingQueue.push({
            key,
            pageNum,
            storedFilename,
            originalFilename,
            isRegenerate: Boolean(isRegenerate),
            timeoutMs,
            promise,
            resolve: resolveFn
        });

        if (typeof document !== "undefined") {
            const accordion = document.getElementById(`page-item-${pageNum}`);
            const errorBox = document.getElementById(`page-error-${pageNum}`);
            if (accordion) {
                accordion.setAttribute("data-queued", "true");
            }
            if (errorBox) {
                errorBox.style.display = "none";
            }
            const queuedAhead = pendingQueue.length - 1 + (activeKey ? 1 : 0);
            setPageLoadingState(
                pageNum,
                true,
                queuedAhead > 0
                    ? `Queued Page ${pageNum} for AI explanation...`
                    : `Analyzing Page ${pageNum} and generating AI explanation...`
            );
        }

        drain();
        return promise;
    }

    return {
        enqueue,
        getStatus: () => ({
            queueLength: pendingQueue.length,
            activeKey,
            isDraining,
            lastGenerationStartedAt
        })
    };
}

const defaultPageExplanationQueue = createPageExplanationQueue();

/**
 * Enqueues or renders an AI walkthrough explanation for a given page.
 * Cached explanations render immediately without entering the generation queue.
 */
function fetchAndRenderPageExplanation(pageNum, storedFilename, originalFilename, isRegenerate = false) {
    if (!pageNum || !storedFilename) return Promise.resolve({ success: false, cached: false });

    const accordion = typeof document !== "undefined" ? document.getElementById(`page-item-${pageNum}`) : null;
    if (typeof document !== "undefined" && !accordion) {
        return Promise.resolve({ success: false, cached: false });
    }

    if (!isRegenerate && typeof document !== "undefined" && renderCachedPageExplanationIfPresent(pageNum)) {
        return Promise.resolve({ success: true, cached: true });
    }

    if (accordion && !isRegenerate && (accordion.getAttribute("data-loading") === "true" || accordion.getAttribute("data-queued") === "true")) {
        return Promise.resolve({ success: true, pending: true });
    }

    return defaultPageExplanationQueue.enqueue({
        pageNum,
        storedFilename,
        originalFilename,
        isRegenerate: Boolean(isRegenerate)
    });
}

/**
 * Opens a page accordion without dispatching a duplicate synthetic toggle event.
 */
function openPageAccordion(accordion) {
    if (!accordion) return;
    const wasOpen = accordion.open;
    accordion.open = true;
    if (!wasOpen && typeof accordion.__triggerAutoExplain === "function") {
        accordion.__triggerAutoExplain();
    }
}

/**
 * Automatically triggers page walkthrough explanation when an accordion dropdown is opened,
 * and attaches handlers for retry and regeneration buttons.
 */
function bindPageExplanationActions() {
    document.querySelectorAll("details.page-accordion").forEach(accordion => {
        if (accordion.getAttribute("data-auto-explain-bound") === "true") return;
        accordion.setAttribute("data-auto-explain-bound", "true");

        const triggerAutoExplain = () => {
            if (!accordion.open) return;

            const pageNum = accordion.getAttribute("data-page");
            const storedFilename = accordion.getAttribute("data-stored");
            const originalFilename = accordion.getAttribute("data-original") || storedFilename;
            const hasText = accordion.getAttribute("data-has-text") !== "false";

            if (!hasText) return;

            // Fast-path cached explanations immediately without touching the generation queue
            if (renderCachedPageExplanationIfPresent(pageNum)) {
                return;
            }

            // Skip duplicate triggers if already queued or loading
            if (accordion.getAttribute("data-loading") === "true" || accordion.getAttribute("data-queued") === "true") {
                return;
            }

            // Otherwise, enqueue on-demand explanation
            fetchAndRenderPageExplanation(pageNum, storedFilename, originalFilename, false);
        };

        accordion.__triggerAutoExplain = triggerAutoExplain;
        accordion.addEventListener("toggle", triggerAutoExplain);

        // If the accordion was already open on initial page load (e.g. Page 1 for short docs), trigger immediately
        if (accordion.open) {
            triggerAutoExplain();
        }
    });

    // Attach click handlers for individual inline retry and regenerate actions (selected page only)
    document.querySelectorAll(".btn-refresh-explanation, .btn-retry-explanation").forEach(btn => {
        if (btn.getAttribute("data-bound") === "true") return;
        btn.setAttribute("data-bound", "true");

        btn.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();

            const pageNum = btn.getAttribute("data-page");
            const storedFilename = btn.getAttribute("data-stored");
            const originalFilename = btn.getAttribute("data-original") || storedFilename;
            const isRegenerate = btn.classList.contains("btn-refresh-explanation") || btn.textContent.toLowerCase().includes("regenerate");

            fetchAndRenderPageExplanation(pageNum, storedFilename, originalFilename, isRegenerate);
        });
    });
}

/**
 * Collects immediate sibling elements following a heading until the next heading of equal or higher level.
 */
function collectSectionSiblings(heading, stopLevels) {
    const levels = stopLevels || ["H1", "H2"];
    const siblings = [];
    let next = heading.nextElementSibling;
    while (next && !levels.includes(next.tagName.toUpperCase())) {
        siblings.push(next);
        next = next.nextElementSibling;
    }
    return siblings;
}

/**
 * Transforms Document Information lists into clean, structured metadata grids.
 */
function enhanceDocumentInformation(container) {
    const headings = container.querySelectorAll("h1, h2, h3, h4");
    headings.forEach(heading => {
        const text = heading.textContent.toLowerCase();
        if ((text.includes("document information") || text.includes("document metadata")) && !heading.closest(".document-meta-card")) {
            heading.classList.add("document-info-heading");
            const siblings = collectSectionSiblings(heading, ["H1", "H2"]);
            const list = siblings.find(el => el.tagName === "UL" || el.tagName === "OL");
            if (list) {
                const metaGrid = document.createElement("div");
                metaGrid.className = "document-meta-card";

                let hasChips = false;
                list.querySelectorAll("li").forEach(li => {
                    const strong = li.querySelector("strong, b");
                    if (strong) {
                        const rawLabel = strong.textContent.replace(/:$/, "").trim();
                        const valText = li.textContent.replace(strong.textContent, "").trim().replace(/^:\s*/, "");

                        const chip = document.createElement("div");
                        chip.className = "meta-chip";

                        const labelEl = document.createElement("span");
                        labelEl.className = "meta-chip-label";
                        labelEl.textContent = rawLabel;

                        const valEl = document.createElement("span");
                        valEl.className = "meta-chip-value";
                        valEl.textContent = valText || "—";

                        chip.appendChild(labelEl);
                        chip.appendChild(valEl);
                        metaGrid.appendChild(chip);
                        hasChips = true;
                    }
                });

                if (hasChips) {
                    list.parentNode.replaceChild(metaGrid, list);
                }
            }
        }
    });
}

/**
 * Packages the Executive Overview or Page Overview section into a distinct callout card.
 */
function enhanceExecutiveOverview(container) {
    const headings = container.querySelectorAll("h1, h2, h3, h4");
    headings.forEach(heading => {
        const text = heading.textContent.toLowerCase();
        if ((text.includes("executive overview") || text.includes("executive summary") || text.includes("page overview") || text === "overview") && !heading.closest(".executive-overview-callout")) {
            heading.classList.add("executive-overview-heading");
            const callout = document.createElement("div");
            callout.className = "executive-overview-callout";

            heading.parentNode.insertBefore(callout, heading);
            callout.appendChild(heading);

            while (callout.nextSibling) {
                const sibling = callout.nextSibling;
                if (sibling.nodeType === Node.ELEMENT_NODE && /^H[1-2]$/i.test(sibling.tagName)) {
                    break;
                }
                callout.appendChild(sibling);
            }
        }
    });
}

/**
 * Packages Key Takeaways sections into an accented callout card.
 */
function enhanceKeyTakeaways(container) {
    const headings = container.querySelectorAll("h1, h2, h3, h4");
    headings.forEach(heading => {
        const text = heading.textContent.toLowerCase();
        if ((text.includes("key takeaways") || text.includes("key findings")) && !heading.closest(".takeaways-callout")) {
            heading.classList.add("takeaways-heading");
            const callout = document.createElement("div");
            callout.className = "takeaways-callout";

            heading.parentNode.insertBefore(callout, heading);
            callout.appendChild(heading);

            while (callout.nextSibling) {
                const sibling = callout.nextSibling;
                if (sibling.nodeType === Node.ELEMENT_NODE && /^H[1-2]$/i.test(sibling.tagName)) {
                    break;
                }
                callout.appendChild(sibling);
            }
        }
    });
}

/**
 * Packages Limitations & Considerations into an alert/callout box.
 */
function enhanceLimitations(container) {
    const headings = container.querySelectorAll("h1, h2, h3, h4");
    headings.forEach(heading => {
        const text = heading.textContent.toLowerCase();
        if (text.includes("limitations") && !heading.closest(".limitations-callout")) {
            heading.classList.add("limitations-heading");
            const callout = document.createElement("div");
            callout.className = "limitations-callout";

            heading.parentNode.insertBefore(callout, heading);
            callout.appendChild(heading);

            while (callout.nextSibling) {
                const sibling = callout.nextSibling;
                if (sibling.nodeType === Node.ELEMENT_NODE && /^H[1-2]$/i.test(sibling.tagName)) {
                    break;
                }
                callout.appendChild(sibling);
            }
        }
    });
}

/**
 * Packages Conclusion & Implications into a distinctive callout card.
 */
function enhanceConclusion(container) {
    const headings = container.querySelectorAll("h1, h2, h3, h4");
    headings.forEach(heading => {
        const text = heading.textContent.toLowerCase();
        if ((text.includes("conclusion") || text.includes("strategic implications")) && !heading.closest(".conclusion-callout")) {
            heading.classList.add("conclusion-heading");
            const callout = document.createElement("div");
            callout.className = "conclusion-callout";

            heading.parentNode.insertBefore(callout, heading);
            callout.appendChild(heading);

            while (callout.nextSibling) {
                const sibling = callout.nextSibling;
                if (sibling.nodeType === Node.ELEMENT_NODE && /^H[1-2]$/i.test(sibling.tagName)) {
                    break;
                }
                callout.appendChild(sibling);
            }
        }
    });
}

/**
 * Packages Q&A Direct Answer sections into a prominent highlight card.
 */
function enhanceQADirectAnswers(container) {
    const headings = container.querySelectorAll("h1, h2, h3, h4");
    headings.forEach(heading => {
        const text = heading.textContent.toLowerCase();
        if (text.includes("direct answer") && !heading.closest(".qa-direct-answer-callout")) {
            heading.classList.add("qa-direct-answer-heading");
            const callout = document.createElement("div");
            callout.className = "qa-direct-answer-callout";

            heading.parentNode.insertBefore(callout, heading);
            callout.appendChild(heading);

            while (callout.nextSibling) {
                const sibling = callout.nextSibling;
                if (sibling.nodeType === Node.ELEMENT_NODE && /^H[1-4]$/i.test(sibling.tagName)) {
                    break;
                }
                callout.appendChild(sibling);
            }
        }
    });
}

/**
 * Master enhancer for all document summary semantic report sections.
 */
function enhanceDocumentSections(container) {
    enhanceDocumentInformation(container);
    enhanceExecutiveOverview(container);
    enhanceKeyTakeaways(container);
    enhanceLimitations(container);
    enhanceConclusion(container);
}

/**
 * Styles math notation into readable serif typography if KaTeX is not loaded.
 */
function wrapFallbackMath(container) {
    const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, null, false);
    const nodesToReplace = [];

    while (walker.nextNode()) {
        const node = walker.currentNode;
        if (node.nodeValue && (node.nodeValue.includes("$") || node.nodeValue.includes("\\("))) {
            nodesToReplace.push(node);
        }
    }

    nodesToReplace.forEach(node => {
        const text = node.nodeValue;
        const replaced = text.replace(/(^|[^\$])\$([^\$\n]+?)\$(?!\$)/g, (m, p, math) => {
            return `${p}<span class="math-fallback">${math}</span>`;
        });
        if (replaced !== text) {
            const span = document.createElement("span");
            span.innerHTML = replaced;
            node.parentNode.replaceChild(span, node);
        }
    });
}

/**
 * Initializes interactive navigation elements: user profile dropdown and mobile drawer toggle.
 */
function initNavbar() {
    const userBtn = document.getElementById("nav-user-btn");
    const userDropdown = document.getElementById("nav-user-dropdown");
    const mobileToggle = document.getElementById("nav-mobile-toggle");
    const mobileMenu = document.getElementById("nav-mobile-menu");

    if (userBtn && userDropdown) {
        userBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            const isOpen = userDropdown.classList.contains("open");
            if (isOpen) {
                userDropdown.classList.remove("open");
                userBtn.setAttribute("aria-expanded", "false");
            } else {
                userDropdown.classList.add("open");
                userBtn.setAttribute("aria-expanded", "true");
            }
        });

        // Close dropdown when clicking outside
        document.addEventListener("click", (e) => {
            if (!userDropdown.contains(e.target)) {
                userDropdown.classList.remove("open");
                userBtn.setAttribute("aria-expanded", "false");
            }
        });

        // Close dropdown on Escape key
        document.addEventListener("keydown", (e) => {
            if (e.key === "Escape" && userDropdown.classList.contains("open")) {
                userDropdown.classList.remove("open");
                userBtn.setAttribute("aria-expanded", "false");
                userBtn.focus();
            }
        });
    }

    if (mobileToggle && mobileMenu) {
        mobileToggle.addEventListener("click", (e) => {
            e.stopPropagation();
            const isOpen = mobileMenu.classList.contains("open");
            if (isOpen) {
                mobileMenu.classList.remove("open");
                mobileToggle.classList.remove("active");
                mobileToggle.setAttribute("aria-expanded", "false");
            } else {
                mobileMenu.classList.add("open");
                mobileToggle.classList.add("active");
                mobileToggle.setAttribute("aria-expanded", "true");
            }
        });

        // Close mobile drawer when clicking outside
        document.addEventListener("click", (e) => {
            if (!mobileMenu.contains(e.target) && !mobileToggle.contains(e.target)) {
                mobileMenu.classList.remove("open");
                mobileToggle.classList.remove("active");
                mobileToggle.setAttribute("aria-expanded", "false");
            }
        });

        // Automatically close mobile menu if resized to desktop breakpoint
        window.addEventListener("resize", () => {
            if (window.innerWidth > 768 && mobileMenu.classList.contains("open")) {
                mobileMenu.classList.remove("open");
                mobileToggle.classList.remove("active");
                mobileToggle.setAttribute("aria-expanded", "false");
            }
        });
    }
}

/**
 * Initializes light/dark theme toggle buttons and synchronizes with localStorage and documentElement.
 */
function initThemeToggle() {
    const toggleBtns = document.querySelectorAll(".btn-theme-toggle");

    const getSavedTheme = () => {
        try {
            return localStorage.getItem("docusense_theme");
        } catch (_) {
            return null;
        }
    };

    const resolveInitialTheme = () => {
        const attrTheme = document.documentElement.getAttribute("data-theme");
        if (attrTheme === "dark" || attrTheme === "light") return attrTheme;
        const saved = getSavedTheme();
        if (saved === "dark" || saved === "light") return saved;
        const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        return prefersDark ? "dark" : "light";
    };

    const applyTheme = (theme) => {
        document.documentElement.setAttribute("data-theme", theme);
        const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
        toggleBtns.forEach(btn => btn.setAttribute("aria-label", label));
    };

    // Ensure theme and button labels are synced on DOMContentLoaded even if head script was deferred/skipped
    applyTheme(resolveInitialTheme());

    toggleBtns.forEach(toggleBtn => {
        if (toggleBtn.getAttribute("data-theme-bound") === "true") return;
        toggleBtn.setAttribute("data-theme-bound", "true");

        toggleBtn.addEventListener("click", () => {
            const currentTheme = document.documentElement.getAttribute("data-theme") || "light";
            const nextTheme = currentTheme === "dark" ? "light" : "dark";
            applyTheme(nextTheme);
            try {
                localStorage.setItem("docusense_theme", nextTheme);
            } catch (_) {}
            toggleBtn.classList.remove("is-toggling");
            void toggleBtn.offsetWidth;
            toggleBtn.classList.add("is-toggling");
            setTimeout(() => toggleBtn.classList.remove("is-toggling"), 480);
        });
    });

    // Follow OS theme changes dynamically when the user has not set an explicit preference
    if (window.matchMedia) {
        const mediaQuery = window.matchMedia("(prefers-color-scheme: dark)");
        const handleSystemChange = (e) => {
            if (!getSavedTheme()) {
                applyTheme(e.matches ? "dark" : "light");
            }
        };
        if (typeof mediaQuery.addEventListener === "function") {
            mediaQuery.addEventListener("change", handleSystemChange);
        }
    }
}

/**
 * Initializes the drag-and-drop PDF upload dropzone, browse trigger, file previews, and clear action.
 */
function initUploadDropzone() {
    const dropzone = document.getElementById("upload-dropzone");
    const fileInput = document.getElementById("pdf_file");
    const browseBtn = document.getElementById("btn-upload-trigger") || document.getElementById("btn-browse-file");
    const defaultContent = document.getElementById("dropzone-content-default");
    const selectedBar = document.getElementById("file-selected-bar");
    const selectedName = document.getElementById("file-selected-name");
    const selectedSize = document.getElementById("file-selected-size");
    const clearBtn = document.getElementById("btn-remove-file") || document.getElementById("btn-clear-file");
    const uploadForm = document.getElementById("upload-form");
    const submitBtn = document.getElementById("upload-btn") || document.getElementById("upload-submit-btn");
    const loadingState = document.getElementById("upload-loading-state");

    if (!dropzone || !fileInput) return;

    const formatBytes = (bytes) => {
        if (!bytes || bytes === 0) return "0 Bytes";
        const k = 1024;
        const sizes = ["Bytes", "KB", "MB", "GB"];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
    };

    const updateDisplay = (file) => {
        if (!file) {
            if (defaultContent) defaultContent.style.display = "block";
            if (selectedBar) selectedBar.style.display = "none";
            if (submitBtn) submitBtn.disabled = true;
            return;
        }

        // Validate PDF extension or MIME type
        const isPdf = file.name.toLowerCase().endsWith(".pdf") || file.type === "application/pdf";
        if (!isPdf) {
            alert("Please select a valid PDF document (.pdf).");
            fileInput.value = "";
            if (submitBtn) submitBtn.disabled = true;
            return;
        }

        if (selectedName) selectedName.textContent = file.name;
        if (selectedSize) selectedSize.textContent = `(${formatBytes(file.size)})`;
        if (defaultContent) defaultContent.style.display = "none";
        if (selectedBar) selectedBar.style.display = "flex";
        if (submitBtn) submitBtn.disabled = false;
    };

    // Drag and Drop event bindings
    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("dragover");
        });
    });

    ["dragleave", "dragend"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("dragover");
        });
    });

    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");

        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            const file = e.dataTransfer.files[0];
            fileInput.files = e.dataTransfer.files;
            updateDisplay(file);
        }
    });

    // Browse button click triggers hidden file input
    if (browseBtn) {
        browseBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            fileInput.click();
        });
    }

    // Direct dropzone click triggers file dialog except when clicking interactive action buttons
    dropzone.addEventListener("click", (e) => {
        const clickedButton = e.target.closest && e.target.closest("button");
        if (clickedButton || e.target === clearBtn || clearBtn?.contains(e.target)) {
            return;
        }
        fileInput.click();
    });

    // File input change handler
    fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files.length > 0) {
            updateDisplay(fileInput.files[0]);
        } else {
            updateDisplay(null);
        }
    });

    // Clear file button
    if (clearBtn) {
        clearBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            e.preventDefault();
            fileInput.value = "";
            updateDisplay(null);
        });
    }

    // Form submit loading feedback
    if (uploadForm && submitBtn) {
        uploadForm.addEventListener("submit", (e) => {
            if (!fileInput.files || fileInput.files.length === 0) {
                return;
            }
            submitBtn.disabled = true;
            submitBtn.classList.add("btn-disabled");
            submitBtn.innerHTML = `
                <div class="spinner" style="width: 16px; height: 16px; border-width: 2px;"></div>
                <span>Analyzing & Indexing PDF...</span>
            `;
            if (loadingState) {
                loadingState.style.display = "flex";
            }
        });
    }
}

/**
 * Initializes password visibility toggles on auth forms.
 */
function initPasswordToggles() {
    document.querySelectorAll(".btn-toggle-password").forEach(btn => {
        if (btn.getAttribute("data-bound") === "true") return;
        btn.setAttribute("data-bound", "true");

        btn.addEventListener("click", (e) => {
            e.preventDefault();
            e.stopPropagation();

            const container = btn.closest(".input-with-icon");
            if (!container) return;

            const input = container.querySelector("input");
            if (!input) return;

            const showIcon = btn.querySelector(".icon-eye-show");
            const hideIcon = btn.querySelector(".icon-eye-hide");

            if (input.type === "password") {
                input.type = "text";
                if (showIcon) showIcon.style.display = "none";
                if (hideIcon) hideIcon.style.display = "inline";
                btn.setAttribute("aria-label", "Hide password");
            } else {
                input.type = "password";
                if (showIcon) showIcon.style.display = "inline";
                if (hideIcon) hideIcon.style.display = "none";
                btn.setAttribute("aria-label", "Show password");
            }
            btn.classList.remove("is-toggled");
            void btn.offsetWidth;
            btn.classList.add("is-toggled");
            setTimeout(() => btn.classList.remove("is-toggled"), 300);
            input.focus();
        });
    });
}

/**
 * Initializes subtle interactive polish for authentication cards:
 * - Pointer-tracked radial spotlight
 * - Submit button loading animation (restored on bfcache pageshow)
 * - Live minimum password length feedback
 */
function initAuthInteractions() {
    const simpleCards = document.querySelectorAll(".auth-simple-card");
    simpleCards.forEach(card => {
        card.addEventListener("pointermove", (e) => {
            const rect = card.getBoundingClientRect();
            const x = ((e.clientX - rect.left) / rect.width) * 100;
            const y = ((e.clientY - rect.top) / rect.height) * 100;
            card.style.setProperty("--mx", `${x.toFixed(1)}%`);
            card.style.setProperty("--my", `${y.toFixed(1)}%`);
        });
    });

    const authForms = document.querySelectorAll(".auth-simple-card form, .auth-card form");
    authForms.forEach(form => {
        const submitBtn = form.querySelector(".btn-submit");
        if (!submitBtn) return;

        const textSpan = submitBtn.querySelector(".btn-submit-text");
        if (textSpan && !submitBtn.getAttribute("data-original-text")) {
            submitBtn.setAttribute("data-original-text", textSpan.textContent.trim());
        }

        form.addEventListener("submit", () => {
            submitBtn.classList.add("is-loading");
            const loadingText = submitBtn.getAttribute("data-loading-text");
            if (textSpan && loadingText) {
                textSpan.textContent = loadingText;
            }
        });
    });

    window.addEventListener("pageshow", () => {
        document.querySelectorAll(".btn-submit.is-loading").forEach(btn => {
            btn.classList.remove("is-loading");
            const textSpan = btn.querySelector(".btn-submit-text");
            const originalText = btn.getAttribute("data-original-text");
            if (textSpan && originalText) {
                textSpan.textContent = originalText;
            }
        });
    });

    const passwordHint = document.querySelector(".auth-password-hint");
    if (passwordHint) {
        const minLen = parseInt(passwordHint.getAttribute("data-min-length") || "12", 10);
        const passwordInput = passwordHint.closest(".form-group")?.querySelector("input[type='password'], input[name='password']");
        if (passwordInput) {
            const updateHint = () => {
                const len = passwordInput.value.length;
                if (len >= minLen) {
                    passwordHint.classList.add("is-valid");
                    passwordHint.textContent = `Password length met (${len}/${minLen}+ characters).`;
                } else {
                    passwordHint.classList.remove("is-valid");
                    passwordHint.textContent = `Must be at least ${minLen} characters long.`;
                }
            };
            passwordInput.addEventListener("input", updateHint);
        }
    }
}

/**
 * Initializes quick suggested prompt chips on the Q&A panel.
 */
function initPromptChips() {
    document.querySelectorAll(".btn-prompt-chip").forEach(chip => {
        if (chip.getAttribute("data-bound") === "true") return;
        chip.setAttribute("data-bound", "true");

        chip.addEventListener("click", (e) => {
            e.preventDefault();
            const prompt = chip.getAttribute("data-prompt");
            const qaInput = document.getElementById("qa-input-field");
            if (qaInput && prompt) {
                qaInput.value = prompt;
                qaInput.focus();
                qaInput.scrollIntoView({ behavior: "smooth", block: "nearest" });
            }
        });
    });
}

/**
 * Initializes the copy summary to clipboard action button.
 */
function initCopySummary() {
    const copyBtn = document.getElementById("btn-copy-summary-top");
    if (!copyBtn) return;

    copyBtn.addEventListener("click", async () => {
        const rawEl = document.getElementById("summary-raw-content");
        const formattedEl = document.getElementById("formatted-summary");
        const textToCopy = (rawEl && rawEl.textContent.trim()) ? rawEl.textContent.trim() : (formattedEl ? formattedEl.innerText.trim() : "");

        if (!textToCopy) return;

        try {
            await navigator.clipboard.writeText(textToCopy);
            const originalHtml = copyBtn.innerHTML;
            copyBtn.innerHTML = `
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="color: var(--color-success);" aria-hidden="true">
                    <polyline points="20 6 9 17 4 12"></polyline>
                </svg>
                <span style="color: var(--color-success);">Copied!</span>
            `;
            setTimeout(() => {
                copyBtn.innerHTML = originalHtml;
            }, 2000);
        } catch (err) {
            console.warn("Could not copy summary to clipboard:", err);
        }
    });
}

/**
 * Initializes live search filtering on the history documents table.
 */
function initHistorySearch() {
    const searchInput = document.getElementById("history-search-input");
    if (!searchInput) return;

    searchInput.addEventListener("input", () => {
        const query = searchInput.value.toLowerCase().trim();
        const rows = document.querySelectorAll(".history-row");
        const emptyState = document.getElementById("search-empty-state");
        let visibleCount = 0;

        rows.forEach(row => {
            const filename = (row.getAttribute("data-filename") || "").toLowerCase();
            if (!query || filename.includes(query)) {
                row.style.display = "";
                visibleCount++;
            } else {
                row.style.display = "none";
            }
        });

        if (emptyState) {
            emptyState.style.display = (visibleCount === 0 && rows.length > 0) ? "block" : "none";
        }
    });
}

/**
 * Animates numeric stat counters on the document analysis overview card.
 */
function initStatCountUp() {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    document.querySelectorAll(".meta-stat-num").forEach(el => {
        const raw = el.textContent.trim();
        if (!/^\d+$/.test(raw)) return;
        const target = parseInt(raw, 10);
        if (target <= 0) return;

        const duration = 480;
        const start = performance.now();
        const step = (now) => {
            const progress = Math.min(1, (now - start) / duration);
            const eased = 1 - Math.pow(1 - progress, 3);
            el.textContent = String(Math.round(target * eased));
            if (progress < 1) {
                requestAnimationFrame(step);
            } else {
                el.textContent = raw;
            }
        };
        el.textContent = "0";
        requestAnimationFrame(step);
    });
}

/**
 * Applies smooth incremental stagger delays to history rows and Q&A turns.
 */
function initStaggeredLists() {
    document.querySelectorAll(".history-row").forEach((row, idx) => {
        row.style.animationDelay = `${Math.min(idx, 12) * 0.04}s`;
    });
    document.querySelectorAll(".qa-turn-card").forEach((card, idx) => {
        card.style.animationDelay = `${Math.min(idx, 8) * 0.05}s`;
    });
}

if (typeof document !== "undefined") {
document.addEventListener("DOMContentLoaded", () => {
    // 0. Initialize interactive UI components
    initNavbar();
    initThemeToggle();
    initUploadDropzone();
    initPasswordToggles();
    initAuthInteractions();
    initPromptChips();
    initCopySummary();
    initHistorySearch();
    initStatCountUp();
    initStaggeredLists();

    // 1. Initial Markdown, LaTeX, and page walkthrough rendering on DOM ready
    renderAllContent();
    bindPageExplanationActions();

    // 2. Re-render once external CDN scripts (Marked, KaTeX) finish loading
    window.addEventListener("load", () => {
        renderAllContent();
    });

    // 3. Page accordion global expand / collapse controls
    const expandPagesBtn = document.getElementById("btn-expand-pages");
    const collapsePagesBtn = document.getElementById("btn-collapse-pages");

    if (expandPagesBtn) {
        expandPagesBtn.addEventListener("click", () => {
            document.querySelectorAll("details.page-accordion").forEach(d => {
                openPageAccordion(d);
            });
        });
    }

    if (collapsePagesBtn) {
        collapsePagesBtn.addEventListener("click", () => {
            document.querySelectorAll("details.page-accordion").forEach(d => d.open = false);
        });
    }

    // 4. Summarize form loading state
    const summarizeForm = document.getElementById("summarize-form");
    const summarizeBtn = document.getElementById("summarize-btn");
    const summarizeLoading = document.getElementById("summarize-loading");

    if (summarizeForm && summarizeBtn) {
        summarizeForm.addEventListener("submit", () => {
            summarizeBtn.disabled = true;
            summarizeBtn.classList.add("btn-disabled");
            summarizeBtn.textContent = "Processing...";
            if (summarizeLoading) {
                summarizeLoading.style.display = "flex";
            }
        });
    }

    // 5. Q&A form submission & loading state
    const qaForm = document.getElementById("qa-form");
    const qaBtn = document.getElementById("qa-btn");
    const qaLoading = document.getElementById("qa-loading");

    if (qaForm && qaBtn) {
        qaForm.addEventListener("submit", () => {
            const input = qaForm.querySelector('input[name="question"]');
            if (input && input.value.trim()) {
                qaBtn.disabled = true;
                qaBtn.classList.add("btn-disabled");
                qaBtn.textContent = "Consulting...";
                if (qaLoading) {
                    qaLoading.style.display = "flex";
                }
            }
        });
    }

    // 6. Reset button and loading states on pageshow (bfcache or page reload)
    window.addEventListener("pageshow", () => {
        if (summarizeBtn) {
            summarizeBtn.disabled = false;
            summarizeBtn.classList.remove("btn-disabled");
            const isRegen = summarizeForm && summarizeForm.querySelector('input[name="regenerate"]');
            summarizeBtn.textContent = isRegen ? "Regenerate Summary" : "Generate Summary";
        }
        if (summarizeLoading) {
            summarizeLoading.style.display = "none";
        }
        if (qaBtn) {
            qaBtn.disabled = false;
            qaBtn.classList.remove("btn-disabled");
            qaBtn.innerHTML = `
                <svg class="btn-send-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                    <line x1="22" y1="2" x2="11" y2="13"></line>
                    <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
                </svg>
                <span>Ask Question</span>
            `;
        }
        if (qaLoading) {
            qaLoading.style.display = "none";
        }
    });
});
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = {
        EXPLAIN_MIN_INTERVAL_MS,
        EXPLAIN_FETCH_TIMEOUT_MS,
        EXPLAIN_MAX_QUEUE_SIZE,
        createPageExplanationQueue,
        executePageExplanationRequest,
        renderCachedPageExplanationIfPresent,
        fetchAndRenderPageExplanation,
        openPageAccordion,
        bindPageExplanationActions,
        bindCitationPills,
    };
}
