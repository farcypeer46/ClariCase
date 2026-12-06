export class ApiError extends Error {
  constructor(message, { status = 0, code = "network", data = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.data = data;
  }
}

const isObject = (value) =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const isText = (value) => typeof value === "string" && value.length > 0;
const optionalText = (value) => value == null || typeof value === "string";
const isScore = (value) =>
  typeof value === "number" &&
  Number.isFinite(value) &&
  value >= 0 &&
  value <= 1;

export function validateHealth(value) {
  return isObject(value) && value.status === "ok" && isText(value.pipeline);
}

export function validateCatalog(value) {
  if (
    !isObject(value) ||
    !Array.isArray(value.teams) ||
    !Array.isArray(value.issues)
  )
    return false;
  const teamIds = new Set();
  const issueIds = new Set();
  for (const team of value.teams) {
    if (
      !isObject(team) ||
      !isText(team.id) ||
      !isText(team.name) ||
      teamIds.has(team.id)
    )
      return false;
    teamIds.add(team.id);
  }
  for (const issue of value.issues) {
    if (
      !isObject(issue) ||
      !isText(issue.id) ||
      !isText(issue.label) ||
      !teamIds.has(issue.team_id) ||
      issueIds.has(issue.id)
    )
      return false;
    issueIds.add(issue.id);
  }
  return teamIds.size > 0 && issueIds.size > 0;
}

export function validateComplaintResponse(value) {
  if (!isObject(value) || !isObject(value.record)) return false;
  const record = value.record;
  if (
    !isText(record.tracking_id) ||
    !isText(record.team_id) ||
    !isText(record.status) ||
    !isScore(record.confidence) ||
    !optionalText(record.issue_id) ||
    !optionalText(record.issue_label) ||
    !optionalText(record.team_name)
  )
    return false;
  if (value.prediction != null && !isObject(value.prediction)) return false;
  const predictions = [
    value.prediction,
    record.prediction_metadata?.original_prediction,
  ];
  return predictions.every((prediction) => {
    if (prediction == null) return true;
    if (!isObject(prediction)) return false;
    return (
      ["top_k", "issue_top_k"].every(
        (key) =>
          prediction[key] == null ||
          (Array.isArray(prediction[key]) &&
            prediction[key].every(
              (item) =>
                isObject(item) &&
                (key === "top_k"
                  ? isScore(item.confidence) &&
                    isText(item.team_id) &&
                    optionalText(item.team_name)
                  : (item.confidence == null || isScore(item.confidence)) &&
                    isText(item.issue_id) &&
                    optionalText(item.issue_label)),
            )),
      ) &&
      (prediction.issue_result == null ||
        (isObject(prediction.issue_result) &&
          optionalText(prediction.issue_result.reason) &&
          (prediction.issue_result.evidence == null ||
            (Array.isArray(prediction.issue_result.evidence) &&
              prediction.issue_result.evidence.every(
                (item) => typeof item === "string",
              )))))
    );
  });
}

export async function api(path, body, options = {}) {
  const isPost = body !== undefined;
  const {
    signal,
    timeoutMs = isPost ? 120000 : 30000,
    validate,
    responseType,
  } = options;
  const controller = new AbortController();
  let timedOut = false;
  let timer;
  const abort = () => controller.abort();
  if (signal?.aborted) abort();
  else signal?.addEventListener("abort", abort, { once: true });
  if (Number.isFinite(timeoutMs) && timeoutMs > 0) {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);
  }
  try {
    if (controller.signal.aborted)
      throw new ApiError("The request was canceled.", { code: "aborted" });
    const res = await fetch("/api" + path, {
      method: isPost ? "POST" : "GET",
      headers: isPost ? { "Content-Type": "application/json" } : undefined,
      body: isPost ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    let data;
    try {
      data =
        res.ok && responseType === "blob" ? await res.blob() : await res.json();
    } catch (error) {
      if (controller.signal.aborted) throw error;
      throw new ApiError(
        res.ok
          ? "The service returned an unreadable response. Please retry."
          : "The request could not be completed. Please retry.",
        { status: res.status, code: res.ok ? "invalid_response" : "http" },
      );
    }
    if (!res.ok) {
      throw new ApiError(
        typeof data?.detail === "string"
          ? data.detail
          : "The request could not be completed. Please check your input.",
        { status: res.status, code: "http", data },
      );
    }
    let valid = isObject(data);
    if (valid && validate) {
      try {
        valid = validate(data) !== false;
      } catch {
        valid = false;
      }
    }
    if (!valid) {
      throw new ApiError(
        "The service returned an incomplete response. Please retry.",
        {
          status: res.status,
          code: "invalid_response",
        },
      );
    }
    return data;
  } catch (error) {
    if (controller.signal.aborted) {
      throw new ApiError(
        timedOut
          ? "The service took too long to respond. Please retry."
          : "The request was canceled.",
        { code: timedOut ? "timeout" : "aborted" },
      );
    }
    if (error instanceof ApiError) throw error;
    throw new ApiError(
      "Could not reach the service. Check the connection and retry.",
    );
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
}
