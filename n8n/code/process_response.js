// Process Ingestion Response: turns the backend reply (or a failure) into the webhook response.
// Input item: the HTTP Request node output (fullResponse): { statusCode, headers, body } or { error }.
const prev = $('Validate URL List').first().json;
const rejected = prev.rejected_results || [];
const duplicatesRemoved = prev.duplicates_removed || 0;

const respond = (httpStatus, response) => ({ json: { http_status: httpStatus, response } });
const fail = (httpStatus, code, message) =>
  respond(httpStatus, { status: 'error', error: { code, message } });

// Network-level failure (connection refused, DNS, timeout): the HTTP node continues on error.
if ($json.statusCode === undefined) {
  const text = typeof $json.error === 'string' ? $json.error : JSON.stringify($json.error || '');
  if (/time(d)?[ -]?out|ETIMEDOUT|ESOCKETTIMEDOUT/i.test(text)) {
    return fail(504, 'backend_timeout', 'The ingestion backend did not respond in time. Documents may still be ingesting; retry the same request later (unchanged pages are skipped).');
  }
  return fail(502, 'backend_unreachable', 'The ingestion backend could not be reached.');
}

const status = $json.statusCode;
const body = $json.body;

if (status >= 500) {
  return fail(502, 'backend_error', 'The ingestion backend reported an internal error.');
}
if (status !== 200) {
  const detail = body && body.error && typeof body.error.message === 'string' ? body.error.message : `HTTP ${status}`;
  return fail(502, 'backend_rejected_request', `The ingestion backend rejected the request: ${detail}`);
}
if (!body || typeof body !== 'object' || !Array.isArray(body.results)) {
  return fail(502, 'bad_backend_response', 'The ingestion backend returned an unexpected response.');
}

const failed = (body.failed || 0) + rejected.length;
const successful = body.successful || 0;
const state = failed === 0 ? 'completed' : successful === 0 ? 'failed' : 'partial';
const httpStatus = state === 'completed' ? 200 : state === 'partial' ? 207 : 422;

return respond(httpStatus, {
  status: state,
  total_urls: (body.total_urls || 0) + rejected.length,
  successful,
  failed,
  skipped: body.skipped || 0,
  duplicates_removed: duplicatesRemoved,
  results: [...body.results, ...rejected],
});
