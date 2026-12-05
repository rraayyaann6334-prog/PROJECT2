/**
 * Safely parses a fetch Response as JSON, surfacing gateway timeouts or plain-text/HTML
 * error pages cleanly instead of throwing opaque SyntaxError JSON parse failures.
 */
export async function parseJsonResponse<T = any>(
  res: Response,
  fallbackError = 'Request failed'
): Promise<T> {
  const rawText = await res.text();
  if (!rawText) {
    if (!res.ok) {
      throw new Error(`${fallbackError} (HTTP ${res.status})`);
    }
    return {} as T;
  }

  let parsed: any = null;
  let isJson = false;
  try {
    parsed = JSON.parse(rawText);
    isJson = true;
  } catch {
    isJson = false;
  }

  if (isJson) {
    if (!res.ok) {
      const serverMsg =
        parsed && typeof parsed === 'object'
          ? parsed.error || parsed.message
          : null;
      throw new Error(serverMsg ? String(serverMsg) : `${fallbackError} (HTTP ${res.status})`);
    }
    return parsed as T;
  }

  if (res.status === 504 || rawText.includes('FUNCTION_INVOCATION_TIMEOUT')) {
    throw new Error(
      'Server execution timed out (HTTP 504). Try switching to Fast budget or selecting fewer features.'
    );
  }

  const snippet = rawText
    .replace(/<[^>]*>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 140);
  throw new Error(
    snippet ? `${fallbackError} (HTTP ${res.status}): ${snippet}` : `${fallbackError} (HTTP ${res.status})`
  );
}
