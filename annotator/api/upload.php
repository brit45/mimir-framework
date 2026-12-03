<?php
require dirname(__DIR__) . '/config.php';
$convertedTemp = null;
try {
    respond((function () use (&$convertedTemp) {
    if ($_SERVER['REQUEST_METHOD'] !== 'POST') fail('POST requis.', 405);
    if (!hash_equals($_SESSION['csrf'], $_SERVER['HTTP_X_CSRF_TOKEN'] ?? '')) fail('Jeton de session invalide. Rechargez la page.', 403);
    if (!isset($_FILES['file']) || !is_array($_FILES['file'])) {
        fail('Aucun fichier reçu. Vérifiez la limite post_max_size de PHP, puis réessayez.');
    }
    $root = root();
    if (($_POST['dataset_root'] ?? null) !== $root) fail('Le dataset actif a changé dans un autre onglet. Rouvrez votre dossier.', 409);
    $file = $_FILES['file'];
    if (($file['error'] ?? UPLOAD_ERR_NO_FILE) !== UPLOAD_ERR_OK) {
        $reason = match ($file['error'] ?? UPLOAD_ERR_NO_FILE) {
            UPLOAD_ERR_INI_SIZE, UPLOAD_ERR_FORM_SIZE => 'Image trop volumineuse pour la configuration PHP.',
            UPLOAD_ERR_PARTIAL => 'Transfert incomplet. Réessayez cette image.',
            UPLOAD_ERR_NO_FILE => 'Aucune image reçue.',
            default => 'Échec du transfert de l’image.',
        };
        fail($reason, 413);
    }
    $relative = $_POST['relative_path'] ?? null;
    if (!is_string($relative) || $relative === '' || str_contains($relative, '\\') ||
        str_starts_with($relative, '/') || str_contains($relative, "\0")) fail('Chemin d’image invalide.');
    $parts = explode('/', $relative);
    foreach ($parts as $part) {
        if ($part === '' || $part === '.' || $part === '..' || strlen($part) > 255 ||
            preg_match('/[\x00-\x1f\x7f]/', $part)) fail('Chemin d’image interdit.', 403);
    }
    if (count($parts) > 1 && count($parts) > 32) fail('Arborescence d’image trop profonde.');
    $filename = end($parts);
    if (in_array($filename, ['dataset.index.json','.annotation_config.json','.annotation_state.json'], true)) fail('Ce fichier interne est géré par le composeur et ne doit pas être importé.', 409);
    $extension = strtolower(pathinfo($filename, PATHINFO_EXTENSION));
    $isImage = in_array($extension, image_extensions(), true);
    $isMedia = in_array($extension, media_extensions(), true);
    $isSidecar = $extension === 'json';
    $isSummary = $filename === 'composition.mimir-meta';
    if (!$isMedia && !$isSidecar && !$isSummary) fail('Format non pris en charge. Importez du texte, des images, de la vidéo, de l’audio ou des métadonnées.');
    $options = dataset_composition();
    if ($isMedia && $options['dataset_type'] !== 'mixed' && media_kind($filename) !== $options['dataset_type']) fail('Ce média ne correspond pas au type de dataset choisi.');
    if (!is_uploaded_file($file['tmp_name'] ?? '')) fail('Fichier transféré invalide.');
    if ($isImage) convertible_image_size($file['tmp_name']);
    if ($isMedia && media_kind($filename) === 'text') {
        if ((int)$file['size'] > 16 * 1024 * 1024) fail('Texte importé limité à 16 Mio.');
        $text = file_get_contents($file['tmp_name']);
        if (str_contains($text, "\0") || !preg_match('//u', $text)) fail('Le texte doit être encodé en UTF-8.');
    }
    if ($isMedia && in_array(media_kind($filename), ['audio','video'], true)) {
        $mime = (new finfo(FILEINFO_MIME_TYPE))->file($file['tmp_name']);
        if (!str_starts_with($mime, 'audio/') && !str_starts_with($mime, 'video/') && !in_array($mime, ['application/ogg'], true)) fail('Contenu audio/vidéo invalide.');
    }
    if ($isSidecar || $isSummary) {
        if ((int)$file['size'] > 4 * 1024 * 1024) fail('Le fichier de métadonnées dépasse 4 Mio.');
        $metadata = json_decode(file_get_contents($file['tmp_name']));
        if (!is_object($metadata)) fail('Le fichier de métadonnées doit contenir un objet JSON valide.');
    }
    $sourcePath = $file['tmp_name']; $sourceSize = (int)$file['size'];
    $format = effective_image_format($relative, $options['image_format']);
    if ($isImage && $format !== 'original' && !is_mask_path($relative)) {
        $convertedTemp = tempnam(sys_get_temp_dir(), 'annotator-convert-');
        if ($convertedTemp === false) fail('Impossible de préparer la conversion.');
        convert_uploaded_image($sourcePath, $format, $convertedTemp);
        $sourcePath = $convertedTemp; clearstatcache(true, $sourcePath); $sourceSize = filesize($sourcePath);
        $parts[count($parts)-1] = pathinfo($filename, PATHINFO_FILENAME) . '.' . ($format === 'jpeg' ? 'jpg' : $format);
        $relative = implode('/', $parts);
    } elseif ($isSidecar && !is_mask_path($relative) && !is_mask_path(substr($relative, 0, -5))) {
        // Legacy extension-qualified sidecars follow the converted media name.
        $mediaName = substr($relative, 0, -5);
        $format = effective_image_format($mediaName, $options['image_format']);
        if ($format !== 'original') $parts[count($parts)-1] = preg_replace('/\.(' . implode('|', image_extensions()) . ')\.json$/i', '.' . ($format === 'jpeg' ? 'jpg' : $format) . '.json', $filename);
        $relative = implode('/', $parts);
    }
    $directory = $root;
    foreach (array_slice($parts, 0, -1) as $part) {
        $directory .= DIRECTORY_SEPARATOR . $part;
        if (is_link($directory)) fail('Les liens symboliques sont interdits dans le dataset.', 409);
        if (!is_dir($directory) && !mkdir($directory, 0755)) fail('Impossible de créer un sous-dossier du dataset.', 500);
        $resolved = realpath($directory);
        if (!$resolved || !inside($resolved, $root)) fail('Dossier d’import hors du dataset.', 403);
        $directory = $resolved;
    }
    $destination = $directory . DIRECTORY_SEPARATOR . end($parts);
    if (is_link($destination) || (file_exists($destination) && !is_file($destination))) fail('La destination n’est pas un fichier ordinaire.', 409);
    if (is_file($destination)) {
        if (filesize($destination) === $sourceSize && hash_file('sha256', $destination) === hash_file('sha256', $sourcePath)) {
            return ['relative_path'=>$relative,'skipped'=>true];
        }
        fail('Une image différente existe déjà à ce chemin. Aucun fichier n’a été remplacé.', 409);
    }
    $target = @fopen($destination, 'xb');
    if (!$target) fail('Impossible de créer le fichier sans écraser un contenu existant.', 409);
    $source = @fopen($sourcePath, 'rb');
    if (!$source) {
        fclose($target); unlink($destination);
        fail('Impossible de lire l’image transférée.', 500);
    }
    $written = stream_copy_to_stream($source, $target);
    fclose($source); fflush($target); fclose($target);
    if ($written !== $sourceSize) {
        unlink($destination);
        fail('Écriture incomplète de l’image importée.', 500);
    }
    return ['relative_path'=>$relative,'skipped'=>false];
    })());
} catch (Throwable $e) {
    if (http_response_code() < 400) http_response_code(400);
    respond(['error'=>$e->getMessage()]);
} finally {
    if (is_string($convertedTemp) && is_file($convertedTemp)) unlink($convertedTemp);
}
