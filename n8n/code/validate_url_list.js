// Validate URL List: checks every URL, drops duplicates, keeps the rest in the original order.
// Rejected URLs are reported back to the caller (they are never sent to the backend).
const MAX_URL_LENGTH = 2048;
const seen = new Set();
const urls = [];
const rejected = [];
let duplicatesRemoved = 0;

// NOTE: the n8n Code-node sandbox has no `URL` constructor (ReferenceError), so URLs are parsed with
// regular expressions. This is a coarse first filter: the backend validates every URL again (and is the
// authority on SSRF rules), so nothing here needs to be exhaustive.
const parseHttpUrl = (value) => {
  const schemeMatch = /^([a-z][a-z0-9+.-]*):/i.exec(value);
  if (!schemeMatch) return { error: 'Not a valid absolute URL.' };
  const scheme = schemeMatch[1].toLowerCase();
  if (scheme !== 'http' && scheme !== 'https') return { error: 'Only http and https URLs are supported.' };
  const m = /^[a-z]+:\/\/([^\/?#]*)([^?#]*)(\?[^#]*)?(#.*)?$/i.exec(value);
  if (!m || /\s/.test(value) || value.indexOf('\\') !== -1) return { error: 'Not a valid absolute URL.' };
  if (m[1].indexOf('@') !== -1) return { error: 'URLs with embedded credentials are not allowed.' };
  const hp = /^(\[[0-9a-f:.]+\]|[^:\[\]]+)(?::(\d{1,5}))?$/i.exec(m[1]);
  if (!hp || (hp[2] !== undefined && Number(hp[2]) > 65535)) return { error: 'Not a valid absolute URL.' };
  const defaultPort = scheme === 'https' ? '443' : '80';
  const port = hp[2] !== undefined && hp[2] !== defaultPort ? `:${hp[2]}` : '';
  // Duplicate key: scheme, lower-case host, non-default port, path without trailing slash, query. Fragment ignored.
  return { key: `${scheme}://${hp[1].toLowerCase()}${port}${m[2].replace(/\/+$/, '')}${m[3] || ''}` };
};

const reject = (value, message) => {
  const shown = typeof value === 'string' ? value : JSON.stringify(value);
  rejected.push({
    status: 'failed',
    requested_url: String(shown).slice(0, 300),
    source_url: null,
    document_id: null,
    source_title: null,
    chunk_count: 0,
    error_code: 'invalid_url',
    error_message: message,
    rejected_by: 'n8n',
  });
};

for (const raw of $json.urls_raw) {
  if (typeof raw !== 'string' || raw.trim() === '') {
    reject(raw, 'Each URL must be a non-empty string.');
    continue;
  }
  const value = raw.trim();
  if (value.length > MAX_URL_LENGTH) {
    reject(value, 'URL is too long.');
    continue;
  }
  const parsed = parseHttpUrl(value);
  if (parsed.error) {
    reject(value, parsed.error);
    continue;
  }
  if (seen.has(parsed.key)) {
    duplicatesRemoved += 1;
    continue;
  }
  seen.add(parsed.key);
  urls.push(value);
}

if (urls.length === 0) {
  return {
    json: {
      ok: false,
      http_status: 422,
      response: {
        status: 'failed',
        total_urls: rejected.length,
        successful: 0,
        failed: rejected.length,
        skipped: 0,
        duplicates_removed: duplicatesRemoved,
        results: rejected,
        error: { code: 'no_valid_urls', message: 'None of the submitted URLs is valid.' },
      },
    },
  };
}

return {
  json: {
    ok: true,
    backend_url: $json.backend_url,
    urls,
    force: $json.force,
    rejected_results: rejected,
    duplicates_removed: duplicatesRemoved,
  },
};
