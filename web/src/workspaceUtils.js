export function clampPageOffset(offset, total, pageSize = 30) {
  const lastPage = Math.max(0, Math.ceil(total / pageSize) - 1) * pageSize;
  return Math.min(Math.max(0, offset), lastPage);
}

// Read the first CSV record, including embedded line breaks and escaped quotes.
// null means the supplied prefix does not yet contain a complete header.
export function parseCsvHeader(source, final = true) {
  const text = source.replace(/^\uFEFF/, "");
  const fields = [];
  let field = "",
    quoted = false,
    atStart = true,
    closedQuote = false;
  const finish = () => {
    fields.push(field.trim());
    const names = fields.map((name) => name.toLowerCase());
    if (new Set(names).size !== names.length)
      throw new Error("Column names must be unique after trimming spaces.");
    return fields.map((name, index) => name || `Unnamed: ${index}`);
  };
  for (let index = 0; index < text.length; index++) {
    const char = text[index];
    if (quoted) {
      if (char !== '"') field += char;
      else if (text[index + 1] === '"') {
        field += '"';
        index++;
      } else if (index === text.length - 1 && !final) return null;
      else {
        quoted = false;
        closedQuote = true;
      }
      continue;
    }
    if (char === ",") {
      fields.push(field.trim());
      field = "";
      atStart = true;
      closedQuote = false;
    } else if (char === "\n" || char === "\r") return finish();
    else if (char === '"' && atStart) {
      quoted = true;
      atStart = false;
    } else {
      if (closedQuote && !/\s/.test(char))
        throw new Error(
          "The CSV header contains an invalid quoted column name.",
        );
      field += char;
      atStart = false;
    }
  }
  if (!final) return null;
  if (quoted) throw new Error("The CSV header has an unclosed quotation mark.");
  if (!text.length) throw new Error("This file is empty.");
  return finish();
}

export async function readCsvHeader(file) {
  if (!file.size) throw new Error("This file is empty.");
  for (
    let size = Math.min(file.size, 16384);
    ;
    size = Math.min(file.size, size * 2)
  ) {
    const header = parseCsvHeader(
      await file.slice(0, size).text(),
      size === file.size,
    );
    if (header) return header;
  }
}

export function isQueuePage(data) {
  return Boolean(
    data &&
      Number.isInteger(data.total) &&
      data.total >= 0 &&
      (data.scope == null || typeof data.scope === "string") &&
      Array.isArray(data.items) &&
      data.items.every(isComplaintRecord),
  );
}

export function isComplaintRecord(data) {
  return Boolean(
    data &&
      typeof data.tracking_id === "string" &&
      typeof data.team_id === "string" &&
      typeof data.status === "string" &&
      ["team_name", "issue_id", "issue_label", "complaint_text"].every(
        (key) => data[key] == null || typeof data[key] === "string",
      ) &&
      (data.version == null ||
        (Number.isInteger(data.version) && data.version >= 0)),
  );
}

export function isBatchStatus(data, jobId) {
  return Boolean(
    data &&
      data.id === jobId &&
      typeof data.state === "string" &&
      Number.isInteger(data.total) &&
      data.total >= 0 &&
      Number.isInteger(data.completed) &&
      data.completed >= 0 &&
      data.completed <= data.total &&
      Array.isArray(data.results) &&
      data.results.every(
        (row) =>
          row &&
          Number.isInteger(row.row) &&
          typeof row.status === "string" &&
          ["team", "error"].every(
            (key) => row[key] == null || typeof row[key] === "string",
          ),
      ),
  );
}

export function scopeDescription(scope) {
  return scope === "newest 50000 records" ? "the newest 50,000 records" : scope;
}

// All reads belong to one job. Stopping cancels the request and drops late results.
export function startBatchPolling({
  load,
  onData,
  onError,
  onComplete,
  setTimer = setTimeout,
  clearTimer = clearTimeout,
}) {
  const controller = new AbortController();
  let stopped = false,
    timer,
    failures = 0;
  async function poll() {
    if (stopped) return;
    try {
      const data = await load(controller.signal);
      if (stopped) return;
      failures = 0;
      onData(data);
      if (data.state === "complete" || data.complete) {
        onComplete();
        return;
      }
      if (data.state === "interrupted") return;
      timer = setTimer(poll, 2000);
    } catch (error) {
      if (stopped || error.code === "aborted") return;
      const transient =
        error.code !== "invalid_response" &&
        (!error.status ||
          error.status === 408 ||
          error.status === 429 ||
          error.status >= 500);
      const retrying = transient && failures < 3;
      const delayMs = retrying ? 1000 * 2 ** failures++ : 0;
      onError(error, { retrying, delayMs });
      if (retrying) timer = setTimer(poll, delayMs);
    }
  }
  void poll();
  return () => {
    stopped = true;
    clearTimer(timer);
    controller.abort();
  };
}
