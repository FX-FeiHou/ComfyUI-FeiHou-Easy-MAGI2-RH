import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// RunningHub 版。素材卡片的外观和操作沿用 Easy H3；类名和拖拽标识独立，可以和标准版同时安装。
// 主模型和 LoRA 不用这里处理：节点定义里写了 rh_resource_model_picker，由平台弹出资源窗口。
const MAIN = "FeiHouEasyMAGI2RH";
const MEDIA = "FeiHouEasyMAGI2RHMedia";
const LIMITS = Object.freeze({ image: 9, video: 3, audio: 3 });
const TAGS = Object.freeze({ image: "Image", video: "Video", audio: "Audio" });
const TITLES = Object.freeze({
    image: "参考图片（最多 9 张）",
    video: "参考视频（最多 3 段，每段 2–30 秒）",
    audio: "参考音频（最多 3 段，每段 2–30 秒）",
});
const ACCEPT = Object.freeze({ image: "image/*", video: "video/*", audio: "audio/*,video/*" });
const EXTENSIONS = Object.freeze({
    image: /\.(png|jpe?g|webp|gif|bmp)$/i,
    video: /\.(mp4|webm|mov|mkv|avi|m4v)$/i,
    audio: /\.(mp3|wav|flac|ogg|m4a|aac|opus|mp4|webm|mov)$/i,
});
const SOCKET_TYPES = Object.freeze({ image: "IMAGE", video: "VIDEO,IMAGE", audio: "AUDIO" });
const REORDER_MIME = "application/x-feihou-magi2-rh-media";
const WHOLE = "00:00-00:00";
// 面板只给最小高度，节点拉长时多出来的高度由 CSS 分给卡片；不用脚本测量，新旧节点模式都不会互相撑高
const PANEL_MIN_HEIGHT = 384;
const SOCKET_GUTTER = 20; // 面板左边留给接口的宽度
const MEDIA_NODE_HEIGHT = 570; // 新建节点的默认高度

const widgetOf = (node, name) => node.widgets?.find((w) => w.name === name);
const stop = (event) => event.stopPropagation();

function element(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
}

function notify(message, severity = "error") {
    const toast = app.extensionManager?.toast;
    if (toast?.add) toast.add({ severity, summary: "Easy MAGI-2 · RH", detail: message, life: 6000 });
    else console.warn(`[Easy MAGI-2 RH] ${message}`);
}

// ---------------------------------------------------------------- 素材数据

function readItems(node) {
    try {
        const items = JSON.parse(widgetOf(node, "media_json")?.value || "{}").items;
        return Array.isArray(items) ? items.filter((i) => LIMITS[i?.type] && i.slot >= 1 && i.slot <= LIMITS[i.type] && i.filename) : [];
    } catch {
        return [];
    }
}

function writeItems(node, items) {
    const widget = widgetOf(node, "media_json");
    if (!widget) return;
    const kinds = Object.keys(LIMITS);
    items.sort((a, b) => kinds.indexOf(a.type) - kinds.indexOf(b.type) || a.slot - b.slot);
    widget.value = items.length ? JSON.stringify({ v: 1, items }) : "";
    node.graph?.change?.();
    app.graph?.setDirtyCanvas?.(true, true);
    renderGallery(node);
}

const findItem = (node, type, slot) => readItems(node).find((i) => i.type === type && i.slot === slot);

function setItem(node, type, slot, record) {
    const items = readItems(node).filter((i) => !(i.type === type && i.slot === slot));
    if (record) items.push({ ...record, type, slot });
    writeItems(node, items);
}

function moveItem(node, type, from, to) {
    const items = readItems(node);
    for (const item of items) {
        if (item.type !== type) continue;
        if (item.slot === from) item.slot = to;
        else if (item.slot === to) item.slot = from;
    }
    writeItems(node, items);
}

function viewUrl(item) {
    const query = new URLSearchParams({ filename: item.filename, subfolder: item.subfolder || "", type: item.storage || "input" });
    return api.apiURL(`/view?${query}`);
}

function fits(type, file) {
    const kind = String(file?.type || "").split("/")[0];
    if (["image", "video", "audio"].includes(kind)) return kind === type || (type === "audio" && kind === "video");
    return EXTENSIONS[type].test(file?.name || "");
}

async function uploadOne(node, type, slot, file) {
    const cell = node.__m2rhCells?.[`${type}${slot}`];
    cell?.classList.add("is-uploading");
    try {
        const body = new FormData();
        body.append("image", file, file.name || `${type}_${slot}`);
        body.append("type", "input");
        const response = await api.fetchApi("/upload/image", { method: "POST", body });
        if (response.status === 413) throw new Error(`${file.name} 太大，超过了平台的上传上限`);
        if (!response.ok) throw new Error(`${file.name} 上传失败（${response.status}）`);
        const saved = await response.json();
        if (!saved?.name) throw new Error("平台没有返回文件名");
        setItem(node, type, slot, { filename: saved.name, subfolder: saved.subfolder || "", storage: saved.type || "input" });
    } catch (error) {
        notify(error?.message || String(error));
    } finally {
        cell?.classList.remove("is-uploading");
    }
}

// 一次给多个文件时，从这张卡片起按文件名顺序往后填（2 排在 10 前面）。
async function uploadMany(node, type, slot, fileList) {
    const all = Array.from(fileList || []);
    const files = all.filter((f) => fits(type, f));
    if (all.length && !files.length) return notify(`这里只能放${{ image: "图片", video: "视频", audio: "音频" }[type]}`);
    files.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: "base" }));
    const room = LIMITS[type] - slot + 1;
    if (files.length > room) notify(`后面只剩 ${room} 张卡片，多出的 ${files.length - room} 个文件没有上传`, "warn");
    for (const [index, file] of files.slice(0, room).entries()) await uploadOne(node, type, slot + index, file);
}

function chooseFiles(node, type, slot) {
    const input = element("input");
    input.type = "file";
    input.multiple = true;
    input.accept = ACCEPT[type];
    input.addEventListener("change", () => uploadMany(node, type, slot, input.files), { once: true });
    input.click();
}

// ---------------------------------------------------------------- 截取与试听

function clock(text) {
    const parts = text.trim().split(":");
    if (parts.length > 3 || !parts.every((p) => /^\d+(\.\d+)?$/.test(p))) return NaN;
    return parts.reduce((total, part) => total * 60 + Number(part), 0);
}

function formatClock(seconds) {
    const minutes = Math.floor(seconds / 60);
    const rest = Math.round((seconds - minutes * 60) * 1000) / 1000;
    return `${String(minutes).padStart(2, "0")}:${rest < 10 ? "0" : ""}${rest}`;
}

// 返回规范写法；写错时返回 null。
function normalizeTrim(text) {
    const value = String(text || "").replaceAll("：", ":").replace(/[－—–]/g, "-").trim();
    if (!value) return WHOLE;
    const parts = value.split("-");
    if (parts.length !== 2) return null;
    const [start, end] = parts.map(clock);
    if (Number.isNaN(start) || Number.isNaN(end) || (end && end <= start)) return null;
    return `${formatClock(start)}-${formatClock(end)}`;
}

function stopPreview(node) {
    const playing = node.__m2rhPlaying;
    if (!playing) return;
    node.__m2rhPlaying = null;
    clearInterval(playing.timer);
    playing.media.pause();
    playing.media.removeAttribute("src");
    playing.media.remove();
    playing.button.textContent = "▶";
}

function togglePreview(node, type, slot, button) {
    const same = node.__m2rhPlaying?.button === button;
    stopPreview(node);
    const item = findItem(node, type, slot);
    if (same || !item) return;
    const [start, end] = (item.trim || WHOLE).split("-").map(clock);
    const media = element(type, "fh-m2rh-preview is-playing");
    if (type === "video") node.__m2rhCells[`${type}${slot}`].append(media);
    const playing = { media, button, timer: null };
    node.__m2rhPlaying = playing;
    button.textContent = "■";
    const finish = () => { if (node.__m2rhPlaying === playing) stopPreview(node); };
    media.addEventListener("loadedmetadata", async () => {
        const until = end > 0 ? Math.min(end, media.duration) : media.duration;
        if (start >= media.duration) { notify("截取起点超出了素材长度"); return finish(); }
        media.currentTime = start;
        try {
            await media.play();
            if (node.__m2rhPlaying === playing) playing.timer = setInterval(() => { if (media.currentTime >= until) finish(); }, 40);
        } catch { finish(); }
    }, { once: true });
    media.addEventListener("ended", finish, { once: true });
    media.addEventListener("error", () => { if (node.__m2rhPlaying === playing) notify("浏览器放不了这个格式，但不影响生成", "warn"); finish(); }, { once: true });
    media.src = viewUrl(item);
}

// ---------------------------------------------------------------- 外接素材
// 每类素材左边有一个空接口，接上一个再出现下一个。编号固定，拔掉一根不影响其他的；接口和卡片编号相同时用接口的。

const socketOf = (input) => {
    const match = /^(image|video|audio)_(\d)(_audio)?$/.exec(input?.name || "");
    return match && { type: match[1], slot: Number(match[2]), sound: Boolean(match[3]) };
};

function linkedItems(node) {
    return (node.inputs || []).flatMap((input) => {
        const socket = input.link != null && socketOf(input);
        return socket && !socket.sound ? [{ type: socket.type, slot: socket.slot, linked: true }] : [];
    });
}

/** 帧序列没有声音，才需要另外接音轨；VIDEO 自带声音。 */
function takesSound(node, slot) {
    const id = node.inputs.find((i) => i.name === `video_${slot}`)?.link;
    const link = id == null ? null : node.graph?.links?.get?.(id) ?? node.graph?.links?.[id];
    return link?.type === "IMAGE";
}

function syncSockets(node) {
    if (node.__m2rhSyncing || !node.inputs) return;
    node.__m2rhSyncing = true;
    try {
        const cards = new Set(readItems(node).map((i) => `${i.type}${i.slot}`));
        const linked = new Set(linkedItems(node).map((i) => `${i.type}${i.slot}`));
        const wanted = new Map();
        for (const [type, limit] of Object.entries(LIMITS)) {
            const slots = Array.from({ length: limit }, (_, i) => i + 1);
            const open = slots.filter((n) => !linked.has(`${type}${n}`));
            const free = open.find((n) => !cards.has(`${type}${n}`)) ?? open[0];
            for (const n of slots) if (n === free || linked.has(`${type}${n}`)) wanted.set(`${type}_${n}`, SOCKET_TYPES[type]);
        }
        for (const { type, slot } of linkedItems(node)) {
            const name = `video_${slot}_audio`;
            if (type === "video" && (takesSound(node, slot) || node.inputs.some((i) => i.name === name && i.link != null))) wanted.set(name, "AUDIO");
        }
        for (let i = node.inputs.length - 1; i >= 0; i -= 1) {
            if (socketOf(node.inputs[i]) && !wanted.has(node.inputs[i].name)) node.removeInput(i);
        }
        for (const [name, type] of wanted) if (!node.inputs.some((i) => i.name === name)) node.addInput(name, type);
        for (const input of node.inputs) {
            const socket = socketOf(input);
            if (!socket) continue;
            const text = `${{ image: "图片", video: "视频", audio: "音频" }[socket.type]} ${socket.slot}${socket.sound ? " 的声音" : ""}`;
            input.tooltip = `${text}（@${TAGS[socket.type]}${socket.slot}）`;
            input.label = globalThis.LiteGraph?.vueNodesMode ? text : " "; // 经典节点里接口紧挨着标题，文字会叠在一起
        }
        const key = [...linked].join();
        if (key !== node.__m2rhLinked) {
            node.__m2rhLinked = key;
            renderGallery(node);
        }
    } finally {
        node.__m2rhSyncing = false;
    }
    placeSockets(node);
    app.graph?.setDirtyCanvas?.(true, true);
}

/** 打开工作流时连线要等整张图建好才齐，所以晚一拍。 */
function scheduleSockets(node) {
    clearTimeout(node.__m2rhTimer);
    node.__m2rhTimer = setTimeout(() => syncSockets(node), 0);
}

/** 让接口停在对应素材区的左边。节点或面板的尺寸变了才重算。 */
function placeSockets(node) {
    const widget = widgetOf(node, "magi2_gallery");
    const gallery = node.__m2rhGallery;
    if (!gallery?.offsetHeight || !Number.isFinite(widget?.y)) return;
    for (const [index, type] of Object.keys(LIMITS).entries()) {
        const section = gallery.children[index];
        const inputs = node.inputs.map((input) => ({ input, socket: socketOf(input) })).filter((i) => i.socket?.type === type)
            .sort((a, b) => a.socket.slot - b.socket.slot || a.socket.sound - b.socket.sound);
        const step = Math.min(18, section.offsetHeight / inputs.length);
        const top = widget.y + section.offsetTop - gallery.offsetTop + 8;
        inputs.forEach(({ input }, i) => {
            const y = Math.round(top + i * step);
            if (input.pos?.[1] !== y) input.pos = [SOCKET_GUTTER / 2, y];
        });
    }
}

// ---------------------------------------------------------------- 素材面板

function reorderPayload(event) {
    if (!Array.from(event.dataTransfer?.types || []).includes(REORDER_MIME)) return null;
    try { return JSON.parse(event.dataTransfer.getData(REORDER_MIME)); } catch { return {}; } // dragover 阶段读不到内容
}

function createCell(node, type, slot) {
    const cell = element("div", `fh-m2rh-slot is-${type}`);
    cell.tabIndex = 0;
    cell.setAttribute("role", "button");
    const open = (event) => {
        event.preventDefault();
        stop(event);
        if (!cell.classList.contains("is-uploading")) chooseFiles(node, type, slot);
    };
    cell.addEventListener("click", open);
    cell.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") open(event); });
    cell.addEventListener("dragstart", (event) => {
        if (!findItem(node, type, slot)) return event.preventDefault();
        stop(event);
        event.dataTransfer.effectAllowed = "move";
        event.dataTransfer.setData(REORDER_MIME, JSON.stringify({ node: String(node.id), type, slot }));
    });
    cell.addEventListener("dragover", (event) => { event.preventDefault(); stop(event); cell.classList.add("is-dragover"); });
    cell.addEventListener("dragleave", () => cell.classList.remove("is-dragover"));
    cell.addEventListener("drop", (event) => {
        event.preventDefault();
        stop(event);
        cell.classList.remove("is-dragover");
        const payload = reorderPayload(event);
        if (!payload) return void uploadMany(node, type, slot, event.dataTransfer?.files);
        if (payload.node === String(node.id) && payload.type === type && payload.slot !== slot) moveItem(node, type, payload.slot, slot);
    });
    return cell;
}

function createTrim(node, type, slot) {
    const row = element("div", "fh-m2rh-trim");
    const input = element("input", "fh-m2rh-trim-input");
    input.type = "text";
    input.title = "截取范围 分:秒-分:秒，00:00-00:00 表示用整段";
    input.addEventListener("keydown", (event) => { stop(event); if (event.key === "Enter") input.blur(); });
    input.addEventListener("change", () => {
        const item = findItem(node, type, slot);
        const trim = normalizeTrim(input.value);
        if (trim === null) notify("截取范围写法不对，例如 00:03-00:08");
        if (item && trim !== null) setItem(node, type, slot, { ...item, trim });
        else input.value = item?.trim || WHOLE;
    });
    const button = element("button", "fh-m2rh-play", "▶");
    button.type = "button";
    button.title = "预览选中的片段";
    button.addEventListener("click", (event) => { event.preventDefault(); stop(event); togglePreview(node, type, slot, button); });
    row.append(input, button);
    node.__m2rhTrims[`${type}${slot}`] = { input, button };
    return row;
}

function renderGallery(node) {
    if (!node.__m2rhCells) return;
    stopPreview(node);
    const items = new Map(readItems(node).map((i) => [`${i.type}${i.slot}`, i]));
    const linked = new Set(linkedItems(node).map((i) => `${i.type}${i.slot}`));
    for (const type of Object.keys(LIMITS)) {
        for (let slot = 1; slot <= LIMITS[type]; slot += 1) {
            const key = `${type}${slot}`;
            const item = items.get(key);
            const cell = node.__m2rhCells[key];
            cell.replaceChildren();
            cell.classList.toggle("has-media", Boolean(item));
            cell.draggable = Boolean(item);
            cell.title = item ? `@${TAGS[type]}${slot}  ${item.filename}\n点击更换，拖动可调换位置` : "点击或拖入文件，可一次放多个";
            cell.setAttribute("aria-label", item ? `${TAGS[type]}${slot} ${item.filename}` : `上传 ${TAGS[type]}${slot}`);
            if (item && type !== "audio") {
                const preview = element(type === "image" ? "img" : "video", "fh-m2rh-preview");
                if (type === "video") { preview.muted = true; preview.preload = "metadata"; preview.playsInline = true; }
                preview.draggable = false;
                preview.src = viewUrl(item) + (type === "video" ? "#t=0.1" : "");
                cell.append(preview);
            }
            cell.append(element("span", "fh-m2rh-badge", String(slot)));
            cell.classList.toggle("is-linked", linked.has(key));
            cell.append(element("span", "fh-m2rh-status", linked.has(key) ? "已外接" : item ? item.filename : "点击或拖入"));
            if (item) {
                const clear = element("button", "fh-m2rh-clear", "×");
                clear.type = "button";
                clear.title = "移除这个素材";
                clear.addEventListener("click", (event) => { event.preventDefault(); stop(event); setItem(node, type, slot, null); });
                cell.append(clear);
            }
            const trim = node.__m2rhTrims[key];
            if (trim) {
                trim.input.value = item?.trim || WHOLE;
                trim.input.disabled = trim.button.disabled = !item || linked.has(key);
            }
        }
    }
    scheduleSockets(node); // 空接口的编号跟着空卡片走
}

function hideWidget(widget) {
    if (!widget) return;
    widget.hidden = true;
    widget.options = { ...widget.options, hidden: true };
    widget.computeSize = () => [0, -4];
}

function addPanel(node, name, content, minHeight, afterName) {
    for (const type of ["pointerdown", "mousedown", "dblclick", "contextmenu"]) content.addEventListener(type, stop);
    const widget = node.addDOMWidget(name, name, content, { serialize: false, margin: 0, getMinHeight: () => minHeight });
    widget.serialize = false;
    const after = node.widgets.findIndex((w) => w.name === afterName);
    const own = node.widgets.indexOf(widget);
    if (after >= 0 && own > after + 1) {
        node.widgets.splice(own, 1);
        node.widgets.splice(after + 1, 0, widget);
    }
    return widget;
}

function setupMedia(node) {
    if (node.__m2rhCells) return;
    hideWidget(widgetOf(node, "media_json"));
    node.__m2rhCells = {};
    node.__m2rhTrims = {};
    const gallery = element("div", "fh-m2rh-gallery");
    for (const type of Object.keys(LIMITS)) {
        const section = element("section", `fh-m2rh-section is-${type}`);
        const grid = element("div", `fh-m2rh-grid is-${type}`);
        for (let slot = 1; slot <= LIMITS[type]; slot += 1) {
            const cell = createCell(node, type, slot);
            node.__m2rhCells[`${type}${slot}`] = cell;
            grid.append(cell);
        }
        section.append(element("div", "fh-m2rh-heading", TITLES[type]), grid);
        if (type !== "image") {
            const trims = element("div", "fh-m2rh-grid is-trim");
            for (let slot = 1; slot <= LIMITS[type]; slot += 1) trims.append(createTrim(node, type, slot));
            section.append(trims);
        }
        gallery.append(section);
    }
    node.__m2rhGallery = gallery;
    node.widgets_start_y = 26; // 接口在面板旁边，不占面板上方的位置
    addPanel(node, "magi2_gallery", gallery, PANEL_MIN_HEIGHT, "media_json");
    syncSockets(node);
    node.setSize([Math.max(440, node.size[0]), Math.max(MEDIA_NODE_HEIGHT, node.size[1])]);
    renderGallery(node);
}

// ---------------------------------------------------------------- @ 引用菜单
// 素材在连着的媒体节点里。监听放在 document 上：经典节点和新版（Vue）节点的提示词框都是普通 textarea。

let menu = null;

function promptNode(textarea) {
    if (textarea?.tagName !== "TEXTAREA") return null;
    const graph = app.canvas?.graph || app.graph;
    const id = textarea.closest?.("[data-node-id]")?.dataset.nodeId;
    if (id !== undefined) {
        const node = graph?.getNodeById?.(id) || graph?.getNodeById?.(Number(id));
        return node?.type === MAIN ? node : null;
    }
    return graph?._nodes?.find((n) => {
        const widget = n.type === MAIN && widgetOf(n, "prompt");
        return widget && (widget.element === textarea || widget.inputEl === textarea);
    }) || null;
}

/** 顺着连线找到媒体节点，中间可以隔着转接点。 */
function mediaNode(node) {
    let current = node, slot = node.inputs?.findIndex((i) => i.name === "media") ?? -1;
    for (let hops = 0; slot >= 0 && hops < 20; hops += 1) {
        const source = current.getInputNode?.(slot);
        if (!source || source.type === MEDIA) return source || null;
        if (source.type !== "Reroute") return null;
        [current, slot] = [source, 0];
    }
    return null;
}

/** 能引用的素材。同一个编号卡片和接口都有时算接口的。 */
function mentionItems(node) {
    const linked = linkedItems(node);
    const taken = new Set(linked.map((i) => `${i.type}${i.slot}`));
    const kinds = Object.keys(LIMITS);
    return [...linked, ...readItems(node).filter((i) => !taken.has(`${i.type}${i.slot}`))]
        .sort((a, b) => kinds.indexOf(a.type) - kinds.indexOf(b.type) || a.slot - b.slot);
}

function closeMenu() {
    menu?.box.remove();
    menu = null;
}

/** 走浏览器自己的编辑命令，这样能用 Ctrl+Z 撤销。 */
function replaceText(textarea, start, end, text) {
    textarea.focus();
    textarea.setSelectionRange(start, end);
    if (document.execCommand(text ? "insertText" : "delete", false, text)) return;
    textarea.setRangeText(text, start, end, "end");
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
}

function insertMention(item) {
    const { textarea, start } = menu;
    const caret = textarea.selectionStart;
    closeMenu();
    replaceText(textarea, start, caret, `@${TAGS[item.type]}${item.slot} `);
}

function highlight(index) {
    menu.index = (index + menu.items.length) % menu.items.length;
    menu.rows.forEach((row, i) => row.classList.toggle("is-active", i === menu.index));
    menu.rows[menu.index].scrollIntoView({ block: "nearest" });
}

function updateMenu(textarea) {
    const main = promptNode(textarea);
    const node = main && mediaNode(main);
    const before = textarea?.value?.slice(0, textarea.selectionStart) ?? "";
    const match = node && /@([A-Za-z]*\d*)$/.exec(before);
    if (!match || /[A-Za-z0-9_.@]/.test(before[match.index - 1] || "")) return closeMenu();
    const query = match[1].toLowerCase();
    const items = mentionItems(node).filter((i) => `${i.type}${i.slot}`.startsWith(query));
    closeMenu();
    if (!items.length) return;
    // 已经完整写好一个标签时不再弹出，免得回车被菜单截走
    if (items.length === 1 && `${items[0].type}${items[0].slot}` === query) return;
    const box = element("div", "fh-m2rh-menu");
    const rows = items.map((item) => {
        const row = element("div", "fh-m2rh-menu-row");
        row.append(makeThumb(item), element("b", "", `@${TAGS[item.type]}${item.slot}`), element("span", "", item.linked ? "已外接" : item.filename));
        row.addEventListener("pointerdown", (event) => { event.preventDefault(); stop(event); insertMention(item); });
        return row;
    });
    box.append(...rows);
    document.body.append(box);
    const rect = placeInText(textarea, match.index);
    const below = rect.bottom + box.offsetHeight + 8 < innerHeight;
    box.style.left = `${Math.max(8, Math.min(rect.left, innerWidth - box.offsetWidth - 8))}px`;
    box.style.top = `${below ? rect.bottom + 4 : Math.max(8, rect.top - box.offsetHeight - 4)}px`;
    menu = { box, rows, items, textarea, start: match.index, index: 0 };
    highlight(0);
}

function installMentions() {
    document.addEventListener("input", (event) => { if (event.target?.tagName === "TEXTAREA" && !event.isComposing) updateMenu(event.target); }, true);
    document.addEventListener("keydown", (event) => {
        if (!menu || event.target !== menu.textarea || event.isComposing) return;
        const action = {
            ArrowDown: () => highlight(menu.index + 1),
            ArrowUp: () => highlight(menu.index - 1),
            Enter: () => insertMention(menu.items[menu.index]),
            Tab: () => insertMention(menu.items[menu.index]),
            Escape: closeMenu,
        }[event.key];
        if (!action) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        action();
    }, true);
    document.addEventListener("pointerdown", (event) => { if (menu && !menu.box.contains(event.target)) closeMenu(); }, true);
    document.addEventListener("wheel", (event) => { if (menu && !menu.box.contains(event.target)) closeMenu(); }, { capture: true, passive: true });
}

// ---------------------------------------------------------------- 提示词里的素材缩略图
// 提示词框仍是原生 textarea（撤销、输入法、复制照旧），上面盖一层排版相同的透明文字，把 @Image1 的位置画成带缩略图的标签。

const MENTION = /(?<![A-Za-z0-9_.@])@(image|figure|图片|图像|图|video|视频|audio|音频|声音)\s?(\d+)/gi; // 与 media.py 一致
const KINDS = { image: "image", figure: "image", 图片: "image", 图像: "image", 图: "image", video: "video", 视频: "video", audio: "audio", 音频: "audio", 声音: "audio" };
const LABELS = { image: "图", video: "视频", audio: "音频" };
const SAME_TEXT = ["fontFamily", "fontSize", "fontWeight", "fontStyle", "fontStretch", "fontKerning", "fontFeatureSettings", "letterSpacing", "wordSpacing", "lineHeight",
    "textAlign", "textIndent", "textTransform", "tabSize", "wordBreak", "overflowWrap", "lineBreak", "direction",
    "paddingTop", "paddingRight", "paddingBottom", "paddingLeft", "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth"];
const layers = new Map(); // textarea -> { box, key, tags, thumbs }
let hover = null;

const findTags = (text) => Array.from(text.matchAll(MENTION), (m) => ({ start: m.index, end: m.index + m[0].length, type: KINDS[m[1].toLowerCase()], slot: Number(m[2]) }));

function makeThumb(item) {
    if (!item?.filename || item.type === "audio") return element("i", "", item ? { image: "▣", video: "▶", audio: "♪" }[item.type] : "?");
    const media = element(item.type === "image" ? "img" : "video");
    if (item.type === "video") { media.muted = true; media.preload = "metadata"; media.playsInline = true; }
    media.src = viewUrl(item) + (item.type === "video" ? "#t=0.1" : "");
    return media;
}

/** 提示词框的文字排版和位置，照着做一层就能和它逐字重合。 */
function textLayout(textarea) {
    const style = getComputedStyle(textarea);
    const place = { left: textarea.offsetLeft, top: textarea.offsetTop, height: textarea.offsetHeight,
        width: textarea.clientWidth + parseFloat(style.borderLeftWidth) + parseFloat(style.borderRightWidth) }; // 不含滚动条
    return { place, look: Object.fromEntries(SAME_TEXT.map((name) => [name, style[name]])) };
}

function applyLayout(box, { place, look }) {
    Object.assign(box.style, look);
    for (const [name, value] of Object.entries(place)) box.style[name] = `${value}px`;
}

/** 第 index 个字在屏幕上的位置；滚出提示词框时取最近的边。 */
function placeInText(textarea, index) {
    const box = element("div", "fh-m2rh-layer"), mark = element("span", "", textarea.value.slice(index, index + 1));
    applyLayout(box, textLayout(textarea));
    box.append(textarea.value.slice(0, index), mark, `${textarea.value.slice(index + 1)}\u200b`);
    textarea.after(box);
    box.scrollTop = textarea.scrollTop;
    const at = mark.getBoundingClientRect(), frame = textarea.getBoundingClientRect();
    box.remove();
    const inside = (y) => Math.max(frame.top, Math.min(y, frame.bottom));
    return { left: at.left, top: inside(at.top), bottom: inside(at.bottom) };
}

function promptBoxes() {
    const nodes = (app.canvas?.graph || app.graph)?._nodes?.filter((n) => n.type === MAIN) || [];
    return nodes.flatMap((node) => {
        const own = widgetOf(node, "prompt")?.element;
        const boxes = own?.isConnected ? [own] : [...document.querySelectorAll(`[data-node-id="${CSS.escape(String(node.id))}"] textarea`)];
        return boxes.filter((box) => box.tagName === "TEXTAREA" && box.offsetWidth).map((box) => [box, node]);
    });
}

function drawTags(textarea, node) {
    textarea.classList.add("fh-m2rh-prompt");
    const source = mediaNode(node);
    const items = source ? mentionItems(source) : [];
    const tags = findTags(textarea.value);
    let layer = layers.get(textarea);
    if (!tags.length) {
        layer?.box.remove();
        layers.delete(textarea);
        return;
    }
    if (!layer?.box.isConnected) {
        layer = { box: element("div", "fh-m2rh-layer"), key: "", tags: [], thumbs: new Map() };
        textarea.after(layer.box);
        layers.set(textarea, layer);
    }
    const layout = textLayout(textarea);
    const key = JSON.stringify([textarea.value, items, layout]);
    if (key !== layer.key) {
        layer.key = key;
        applyLayout(layer.box, layout);
        const thumbs = new Map(), parts = [];
        let at = 0;
        layer.tags = tags.map((tag, index) => {
            const item = items.find((i) => i.type === tag.type && i.slot === tag.slot);
            const name = `${index}|${tag.type}${tag.slot}|${item?.filename ? viewUrl(item) : item ? "linked" : ""}`;
            thumbs.set(name, layer.thumbs.get(name) || makeThumb(item)); // 打字时沿用旧的，画面不闪
            const mark = element("span", `fh-m2rh-tag${item ? "" : " is-missing"}`, textarea.value.slice(tag.start, tag.end));
            const face = element("span");
            face.append(thumbs.get(name), element("b", "", `${LABELS[tag.type]}${tag.slot}`));
            mark.append(face);
            parts.push(textarea.value.slice(at, tag.start), mark);
            at = tag.end;
            return { ...tag, item, mark };
        });
        layer.thumbs = thumbs;
        layer.box.replaceChildren(...parts, `${textarea.value.slice(at)}\u200b`);
    }
    layer.box.scrollTop = textarea.scrollTop;
}

function refreshTags() {
    const boxes = new Map(promptBoxes());
    for (const [textarea, layer] of layers) {
        if (boxes.has(textarea)) continue;
        layer.box.remove();
        layers.delete(textarea);
    }
    for (const [textarea, node] of boxes) drawTags(textarea, node);
    if (hover && !hover.tag.mark.isConnected) closeHover();
}

function closeHover() {
    hover?.box.remove();
    hover = null;
}

/** 鼠标停在标签上时显示大图；视频静音循环播放。 */
function openHover(tag) {
    if (hover?.tag === tag) return;
    closeHover();
    const box = element("div", "fh-m2rh-hover");
    const { item } = tag;
    const title = `@${TAGS[tag.type]}${tag.slot}`;
    const place = () => {
        const rect = tag.mark.getBoundingClientRect();
        const above = rect.top - box.offsetHeight - 6;
        box.style.left = `${Math.max(8, Math.min(rect.left, innerWidth - box.offsetWidth - 8))}px`;
        box.style.top = `${above >= 8 ? above : rect.bottom + 6}px`;
    };
    if (item?.filename && item.type !== "audio") {
        const media = makeThumb(item);
        if (item.type === "video") { media.loop = true; media.autoplay = true; }
        for (const type of ["load", "loadedmetadata"]) media.addEventListener(type, place);
        box.append(media);
    }
    box.append(element("div", "", item ? `${title}  ${item.filename || "已外接"}` : `${title} 没有对应的素材`));
    document.body.append(box);
    hover = { box, tag };
    place();
}

/** 标签当成一个整体：光标不停在中间，退格和 Delete 一次删掉整个。 */
function installTags() {
    let caret = 0, composing = false;
    document.addEventListener("compositionstart", () => { composing = true; }, true);
    document.addEventListener("compositionend", () => { composing = false; }, true);
    document.addEventListener("selectionchange", () => {
        const textarea = document.activeElement, layer = layers.get(textarea);
        if (!layer || composing) return;
        const { selectionStart: now, selectionEnd: end } = textarea;
        const tag = now === end && findTags(textarea.value).find((t) => t.start < now && now < t.end);
        if (!tag) { caret = now; return; }
        caret = caret === tag.start ? tag.end : caret === tag.end || now - tag.start < tag.end - now ? tag.start : tag.end;
        textarea.setSelectionRange(caret, caret);
    });
    document.addEventListener("keydown", (event) => {
        const textarea = event.target;
        if (!layers.has(textarea) || !["Backspace", "Delete"].includes(event.key) || event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
        const { selectionStart: at, selectionEnd: end } = textarea;
        const tag = at === end && findTags(textarea.value).find((t) => (event.key === "Backspace" ? t.end : t.start) === at);
        if (!tag) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        replaceText(textarea, tag.start, tag.end, "");
    }, true);
    document.addEventListener("input", (event) => { if (promptNode(event.target)) refreshTags(); }, true);
    document.addEventListener("scroll", (event) => {
        const layer = layers.get(event.target);
        if (layer) { layer.box.scrollTop = event.target.scrollTop; closeHover(); }
    }, true);
    document.addEventListener("pointermove", (event) => {
        const tag = !event.buttons && layers.get(event.target)?.tags.find(({ mark }) => {
            const rect = mark.getBoundingClientRect();
            return event.clientX >= rect.left && event.clientX <= rect.right && event.clientY >= rect.top && event.clientY <= rect.bottom;
        });
        if (tag) openHover(tag); else closeHover();
    }, { capture: true, passive: true });
    for (const type of ["pointerdown", "wheel", "keydown"]) document.addEventListener(type, closeHover, { capture: true, passive: true });
    setInterval(refreshTags, 300); // 换素材、改连线、缩放节点、切换工作流都没有统一的事件，定时核对，没变化就不重画
}

// ---------------------------------------------------------------- 样式

const STYLE = `
.dom-widget:has(> .fh-m2rh-gallery) { pointer-events: none !important; }
.fh-m2rh-gallery > * { pointer-events: auto; }
.fh-m2rh-gallery { box-sizing: border-box; padding: 4px 10px 4px 20px; color: var(--input-text, #ddd); font: 11px/1.4 system-ui, "Segoe UI", sans-serif; }
.fh-m2rh-gallery { height: 100%; min-height: 0; }
.fh-m2rh-gallery { display: flex; flex-direction: column; gap: 8px; }
.fh-m2rh-section { display: flex; flex-direction: column; gap: 4px; min-height: 0; }
.fh-m2rh-section.is-image { flex: 3 0 auto; }
.fh-m2rh-section.is-video { flex: 1 0 auto; }
.fh-m2rh-section.is-audio { flex: .4 0 auto; }
.fh-m2rh-heading { font-size: 10px; font-weight: 650; line-height: 16px; opacity: .6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.fh-m2rh-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px; }
.fh-m2rh-grid:not(.is-trim) { flex: 1 0 auto; grid-auto-rows: minmax(48px, 1fr); }
.fh-m2rh-grid.is-audio:not(.is-trim) { grid-auto-rows: minmax(34px, 1fr); }
.fh-m2rh-slot { position: relative; min-width: 0; overflow: hidden; box-sizing: border-box; border: 1px dashed rgba(128,128,128,.45); border-radius: 7px; background: rgba(128,128,128,.08); cursor: pointer; transition: border-color .12s, background-color .12s; }
.fh-m2rh-slot:hover, .fh-m2rh-slot:focus-visible, .fh-m2rh-slot.is-dragover { border-color: rgba(0,226,187,.7); background: rgba(0,226,187,.09); outline: none; }
.fh-m2rh-slot.has-media { border-style: solid; }
.fh-m2rh-slot.is-linked { border: 1px solid rgba(0,226,187,.7); }
.fh-m2rh-slot.is-uploading { opacity: .5; cursor: wait; }
.fh-m2rh-preview { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; object-position: center top; background: #111; pointer-events: none; }
.fh-m2rh-badge { position: absolute; left: 4px; top: 4px; min-width: 17px; height: 17px; border-radius: 5px; background: rgba(0,0,0,.68); color: #fff; font: 700 9px/17px Consolas, monospace; text-align: center; pointer-events: none; }
.fh-m2rh-status { position: absolute; left: 4px; right: 4px; bottom: 4px; overflow: hidden; padding: 0 4px; border-radius: 4px; font-size: 9px; line-height: 14px; text-align: center; text-overflow: ellipsis; white-space: nowrap; pointer-events: none; opacity: .6; }
.fh-m2rh-slot.has-media .fh-m2rh-status { background: rgba(0,0,0,.62); color: #fff; opacity: 1; }
.fh-m2rh-clear { position: absolute; right: 4px; top: 4px; width: 18px; height: 18px; padding: 0; border: 0; border-radius: 5px; background: rgba(0,0,0,.7); color: #fff; font: 700 14px/1 system-ui; cursor: pointer; }
.fh-m2rh-clear:hover, .fh-m2rh-clear:focus-visible { background: rgba(212,70,70,.9); outline: none; }
.fh-m2rh-trim { display: flex; gap: 3px; min-width: 0; }
.fh-m2rh-trim-input { flex: 1; min-width: 0; height: 24px; box-sizing: border-box; padding: 1px 5px; border: 1px solid rgba(128,128,128,.4); border-radius: 4px; background: var(--comfy-input-bg, #222); color: inherit; font: 10px Consolas, monospace; outline: none; }
.fh-m2rh-trim-input:focus { border-color: rgba(79,150,255,.9); }
.fh-m2rh-play { border: 1px solid rgba(128,128,128,.4); border-radius: 4px; background: var(--comfy-input-bg, #222); color: inherit; font-size: 11px; cursor: pointer; }
.fh-m2rh-play { flex: 0 0 24px; height: 24px; padding: 0; }
.fh-m2rh-trim-input:disabled, .fh-m2rh-play:disabled { opacity: .42; cursor: not-allowed; }
.fh-m2rh-prompt { line-height: 2 !important; }
.fh-m2rh-layer { position: absolute; z-index: 1; overflow: hidden; box-sizing: border-box; border: 0 solid transparent; color: transparent; white-space: pre-wrap; pointer-events: none; user-select: none; }
.fh-m2rh-tag { position: relative; }
.fh-m2rh-tag > span { position: absolute; left: -1px; right: 0; top: 50%; height: 1.85em; display: flex; align-items: center; gap: .15em; overflow: hidden; transform: translateY(-50%); border-radius: .3em; background: linear-gradient(rgba(0,226,187,.2), rgba(0,226,187,.2)), var(--comfy-input-bg, #222); color: var(--input-text, #ddd); line-height: 1.85em; letter-spacing: 0; white-space: nowrap; }
.fh-m2rh-tag img, .fh-m2rh-tag video, .fh-m2rh-tag i { width: 0; height: 100%; flex: 1 1 0; object-fit: cover; font-style: normal; text-align: center; }
.fh-m2rh-tag b { flex: none; padding-right: .15em; font-size: .84em; font-weight: 600; }
.fh-m2rh-tag.is-missing > span { background: linear-gradient(rgba(255,90,90,.25), rgba(255,90,90,.25)), var(--comfy-input-bg, #222); color: #ff9b9b; }
.fh-m2rh-hover { position: fixed; z-index: 10001; max-width: 260px; padding: 4px; border: 1px solid rgba(128,128,128,.4); border-radius: 8px; background: var(--comfy-menu-bg, #1f2126); color: var(--input-text, #ddd); box-shadow: 0 10px 30px rgba(0,0,0,.45); font: 11px/1.5 system-ui, "Segoe UI", sans-serif; pointer-events: none; }
.fh-m2rh-hover img, .fh-m2rh-hover video { display: block; max-width: 250px; max-height: 250px; margin: 0 auto; border-radius: 5px; }
.fh-m2rh-hover div { overflow: hidden; padding: 2px 3px 0; text-overflow: ellipsis; white-space: nowrap; }
.fh-m2rh-menu { position: fixed; z-index: 10000; min-width: 220px; max-width: 360px; max-height: 260px; overflow-y: auto; padding: 4px; border: 1px solid rgba(128,128,128,.4); border-radius: 8px; background: var(--comfy-menu-bg, #1f2126); color: var(--input-text, #ddd); box-shadow: 0 10px 30px rgba(0,0,0,.45); font: 12px/1.4 system-ui, "Segoe UI", sans-serif; }
.fh-m2rh-menu-row { display: flex; align-items: center; gap: 8px; padding: 4px 6px; border-radius: 5px; cursor: pointer; }
.fh-m2rh-menu-row.is-active, .fh-m2rh-menu-row:hover { background: rgba(0,226,187,.16); }
.fh-m2rh-menu-row img, .fh-m2rh-menu-row video, .fh-m2rh-menu-row i { width: 28px; height: 28px; flex: 0 0 28px; border-radius: 4px; object-fit: cover; line-height: 28px; text-align: center; font-style: normal; }
.fh-m2rh-menu-row span { overflow: hidden; opacity: .6; text-overflow: ellipsis; white-space: nowrap; }
`;

function prepareNode(node) {
    if (node.comfyClass !== MEDIA || node.__m2rhReady) return;
    node.__m2rhReady = true;
    setupMedia(node);
    // 打开工作流、粘贴和撤销时，控件值在 nodeCreated 之后才写回
    const configured = node.onConfigure;
    node.onConfigure = function (...args) {
        const result = configured?.apply(this, args);
        renderGallery(this);
        return result;
    };
    const connected = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const result = connected?.apply(this, args);
        if (!this.__m2rhSyncing) scheduleSockets(this);
        return result;
    };
    const drawn = node.onDrawForeground;
    node.onDrawForeground = function (...args) {
        placeSockets(this);
        return drawn?.apply(this, args);
    };
    const serialized = node.onSerialize;
    node.onSerialize = function (info, ...args) {
        const result = serialized?.call(this, info, ...args);
        for (const input of info?.inputs || []) if (socketOf(input)) delete input.pos; // 位置每次按面板重算
        return result;
    };
    const removed = node.onRemoved;
    node.onRemoved = function (...args) {
        stopPreview(this);
        closeMenu();
        return removed?.apply(this, args);
    };
}

app.registerExtension({
    name: "FeiHou.EasyMAGI2RH",
    // RH change --start--
    rh: {
        type: "nodes",
        nodes: [
            "FeiHouEasyMAGI2RH",
            "FeiHouEasyMAGI2RHLoader",
            "FeiHouEasyMAGI2RHLora",
            "FeiHouEasyMAGI2RHMedia",
            "FeiHouEasyMAGI2RHOutput",
            "FeiHouEasyMAGI2RHSecond",
        ],
    },
    // RH change --end--
    setup() {
        const style = element("style", "", STYLE);
        document.head.append(style);
        installMentions();
        installTags();
        // 平台可能在节点已经放到画布上之后才加载本扩展
        for (const node of app.graph?._nodes || []) prepareNode(node);
    },
    nodeCreated: prepareNode,
});
