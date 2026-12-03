<?php
require dirname(__DIR__) . '/config.php';
try {
    if (($_GET['dataset_root'] ?? null) !== root()) fail('Dataset actif différent.', 409);
    $p = image_path($_GET['image'] ?? '');
    $mime = (new finfo(FILEINFO_MIME_TYPE))->file($p);
    $kind = media_kind($p);
    if ($kind === 'text') $mime = 'text/plain; charset=utf-8';
    elseif (!str_starts_with($mime, $kind . '/') && !in_array($mime, ['application/ogg','application/octet-stream'], true)) fail('Format de média invalide.', 415);
    session_write_close(); header('Content-Type: ' . $mime); header('X-Content-Type-Options: nosniff'); header('Cache-Control: no-store'); serve_media($p);
} catch (Throwable $e) { if (http_response_code() < 400) http_response_code(400); echo htmlspecialchars($e->getMessage()); }
