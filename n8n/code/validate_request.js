// Validate Request: checks the shape of the webhook body (runs once per webhook call).
// Input item: { body, headers, ..., backend_url, max_urls } (headers/body come from the Webhook node,
// backend_url/max_urls from the "Workflow Config" node).
const body = $json.body;
const maxUrls = $json.max_urls;

const fail = (httpStatus, code, message) => ({
  json: { ok: false, http_status: httpStatus, response: { status: 'error', error: { code, message } } },
});

if (body === null || typeof body !== 'object' || Array.isArray(body)) {
  return fail(400, 'invalid_payload', 'The request body must be a JSON object such as {"urls": ["https://example.com/article"]}.');
}
if (!Array.isArray(body.urls)) {
  return fail(400, 'invalid_payload', '"urls" must be an array of URL strings.');
}
if (body.urls.length === 0) {
  return fail(400, 'invalid_payload', '"urls" must contain at least one URL.');
}
if (body.urls.length > maxUrls) {
  return fail(400, 'too_many_urls', `At most ${maxUrls} URLs are allowed per request (received ${body.urls.length}).`);
}
if (body.force !== undefined && typeof body.force !== 'boolean') {
  return fail(400, 'invalid_payload', '"force" must be true or false.');
}

return {
  json: {
    ok: true,
    backend_url: String($json.backend_url).replace(/\/+$/, ''),
    urls_raw: body.urls,
    force: body.force === true,
  },
};
