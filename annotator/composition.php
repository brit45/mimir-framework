<?php
function composition_options(array $data): array {
    $type = $data['dataset_type'] ?? null; $format = $data['image_format'] ?? 'original';
    if (!in_array($type, ['text','image','video','audio','mixed'], true)) fail('Choisissez le type de dataset : texte, images, vidéo, audio ou mixte.');
    if (!in_array($format, ['original','png','jpeg','webp','bmp'], true)) fail('Format de conversion d’image invalide.');
    if (!in_array($type, ['image','mixed'], true) && $format !== 'original') fail('La conversion nécessite un dataset images ou mixte.');
    if ($format !== 'original' && (!is_executable('/usr/bin/convert') || !function_exists('proc_open'))) fail('Conversion indisponible : installez ImageMagick (convert).');
    return ['dataset_type'=>$type,'image_format'=>$format];
}
function dataset_composition(): array {
    $path = root() . '/.annotation_config.json';
    if (!file_exists($path) && !is_link($path)) return ['dataset_type'=>'mixed','image_format'=>'original'];
    if (is_link($path) || !is_file($path)) fail('Configuration de composition non ordinaire.', 409);
    // Reading an existing dataset must also work without the converter installed.
    $data = read_json($path);
    if (!in_array($data['dataset_type'] ?? null, ['text','image','video','audio','mixed'], true) ||
        !in_array($data['image_format'] ?? null, ['original','png','jpeg','webp','bmp'], true)) fail('Configuration de composition invalide.');
    return $data;
}
function effective_image_format(string $path, string $requested): string {
    $extension = strtolower(pathinfo($path, PATHINFO_EXTENSION));
    if (!in_array($extension, ['png','jpg','jpeg'], true)) return 'png';
    // Legacy WebP/BMP output settings now normalize to the supported PNG format.
    if (in_array($requested, ['webp','bmp'], true)) return 'png';
    return $requested;
}
function convertible_image_size(string $source): array {
    $size = @getimagesize($source);
    if (!$size) {
        $raw = media_command(['/usr/bin/identify','-limit','memory','256MiB','-limit','map','512MiB','-ping','-format','%w %h', $source . '[0]'], 15);
        if ($raw !== null && preg_match('/^(\d+) (\d+)$/', trim($raw), $match)) $size = [(int)$match[1],(int)$match[2]];
    }
    if (!$size || $size[0] <= 0 || $size[1] <= 0 || $size[0] * $size[1] > 40000000) fail('Conversion limitée aux images décodables de 40 mégapixels maximum.');
    return $size;
}
function convert_uploaded_image(string $source, string $format, string $destination): void {
    $size = convertible_image_size($source);
    $command = ['/usr/bin/convert','-limit','memory','256MiB','-limit','map','512MiB',$source . '[0]','-strip'];
    if ($format === 'jpeg') array_push($command, '-background','white','-alpha','remove','-alpha','off','-quality','92');
    elseif ($format === 'webp') array_push($command, '-define','webp:lossless=true');
    $command[] = $format . ':' . $destination;
    if (media_command($command, 15) === null) fail('Conversion échouée : format non disponible, image illisible ou délai dépassé.');
    $result = @getimagesize($destination);
    $expected = ['png'=>IMAGETYPE_PNG,'jpeg'=>IMAGETYPE_JPEG,'webp'=>IMAGETYPE_WEBP,'bmp'=>IMAGETYPE_BMP];
    if (!$result || $result[2] !== $expected[$format] || $result[0] !== $size[0] || $result[1] !== $size[1]) fail('Le résultat de la conversion est invalide.');
}

// Called under the dataset lock, before annotation repair and index generation.
function normalize_dataset_images(array &$repairs, array &$warnings): void {
    $files = []; $renamed = [];
    $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator(root(), FilesystemIterator::SKIP_DOTS), RecursiveIteratorIterator::LEAVES_ONLY, RecursiveIteratorIterator::CATCH_GET_CHILD);
    foreach ($it as $entry) {
        $extension = strtolower($entry->getExtension());
        if ($entry->isFile() && in_array($extension, image_extensions(), true) && !in_array($extension, ['png','jpg','jpeg'], true)) $files[] = $entry->getPathname();
    }
    foreach ($files as $source) {
        $relative = substr($source, strlen(root()) + 1);
        $temporary = null; $published = false; $destination = '';
        try {
            if (is_link($source) || is_mask_path($relative)) continue;
            image_path($relative);
            $canonical = sidecar($source); // Refuse ambiguous stems and sidecar symlinks.
            $destination = substr($source, 0, strrpos($source, '.')) . '.png';
            if (file_exists($destination) || is_link($destination)) fail('Un PNG existe déjà : aucun fichier remplacé.', 409);
            $temporary = tempnam(dirname($source), '.annotator-png-');
            if ($temporary === false) fail('Impossible de préparer la conversion.');
            convert_uploaded_image($source, 'png', $temporary);
            if (!link($temporary, $destination)) fail('Impossible de publier le PNG sans écraser un fichier.', 409);
            $published = true;
            $legacy = $source . '.json';
            if (!file_exists($canonical) && is_file($legacy) && !is_link($legacy)) atomic_write($canonical, read_json($legacy));
            $backup = $source . '.converted-' . bin2hex(random_bytes(6)) . '.bak';
            if (!rename($source, $backup)) fail('Impossible de conserver l’original : conversion annulée.');
            $published = false;
            $renamed[$relative] = substr($destination, strlen(root()) + 1);
            $repairs[] = $relative . ' : converti en PNG, original conservé en .bak.';
        } catch (Throwable $e) {
            if ($published) unlink($destination);
            $warnings[] = $relative . ' : conversion PNG impossible — ' . $e->getMessage();
            http_response_code(200);
        } finally {
            if (is_string($temporary) && is_file($temporary)) unlink($temporary);
        }
    }
    remap_media_paths($renamed);
}

// Explicit conversion uses one complete media transaction per request. PNGs,
// masks and symlinks are excluded; unlike scan normalization, JPEGs participate.
function png_conversion_mask_paths(): array {
    $masks = [];
    foreach ($_SESSION['mask_links'] ?? [] as $paths) foreach ($paths as $path) $masks[$path] = true;
    $path = annotator_index_path();
    if (is_file($path)) {
        $document = read_json($path);
        foreach ($document['profiles'] ?? [] as $profile) {
            if (!is_array($profile) || !is_array($profile['splits'] ?? null)) fail('Profils de l’index invalides.',409);
            foreach ($profile['splits'] as $entries) {
                if (!is_array($entries)) fail('Partition de l’index invalide.',409);
                foreach ($entries as $entry) {
                    if (!is_array($entry)) fail('Entrée de l’index invalide.',409);
                    if (is_string($entry['mask']['path'] ?? null)) $masks[$entry['mask']['path']] = true;
                    foreach ($entry['mask_candidates'] ?? [] as $mask) if (is_string($mask)) $masks[$mask] = true;
                }
            }
        }
    }
    return $masks;
}
function png_conversion_plan(): array {
    $files = []; $linkedTargets = []; $preserved = ['png'=>0,'masks'=>0,'symlinks'=>0,'linked_sources'=>0]; $masks = png_conversion_mask_paths();
    $it = new RecursiveIteratorIterator(new RecursiveDirectoryIterator(root(), FilesystemIterator::SKIP_DOTS), RecursiveIteratorIterator::LEAVES_ONLY, RecursiveIteratorIterator::CATCH_GET_CHILD);
    foreach ($it as $entry) {
        if (!$entry->isFile() || !in_array(strtolower($entry->getExtension()), image_extensions(), true)) continue;
        $relative = substr($entry->getPathname(), strlen(root()) + 1);
        if ($entry->isLink()) { $preserved['symlinks']++; $target = realpath($entry->getPathname()); if ($target !== false) $linkedTargets[$target] = true; continue; }
        if (is_mask_path($relative) || isset($masks[$relative])) { $preserved['masks']++; continue; }
        if (strtolower($entry->getExtension()) === 'png') { $preserved['png']++; continue; }
        $files[] = $relative;
    }
    $files = array_values(array_filter($files, function ($relative) use ($linkedTargets,&$preserved) {
        if (isset($linkedTargets[realpath(root() . '/' . $relative)])) { $preserved['linked_sources']++; return false; }
        return true;
    }));
    sort($files, SORT_NATURAL);
    if ($files && (!is_executable('/usr/bin/convert') || !function_exists('proc_open'))) fail('Conversion indisponible : installez ImageMagick (convert).');
    return ['files'=>$files,'preserved'=>$preserved];
}
function png_conversion_json(array $value): string {
    return json_encode($value, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR) . "\n";
}
function png_conversion_stage(string $path, string $bytes): string {
    if (is_link($path) || (file_exists($path) && !is_file($path))) fail('Métadonnée de conversion non ordinaire.', 409);
    $temporary = tempnam(dirname($path), '.annotation-tmp-png-');
    if ($temporary === false) fail('Impossible de préparer les métadonnées PNG.', 500);
    try {
        if (file_put_contents($temporary, $bytes, LOCK_EX) !== strlen($bytes)) fail('Métadonnées PNG incomplètes : espace ou permissions insuffisants.', 500);
        return $temporary;
    } catch (Throwable $e) { if (is_file($temporary)) unlink($temporary); throw $e; }
}
function convert_dataset_image_png(string $relative): array {
    $source = image_path($relative);
    if (is_link($source) || is_mask_path($relative) || isset(png_conversion_mask_paths()[$relative])) return ['source'=>$relative,'destination'=>$relative,'status'=>'skipped'];
    if (strtolower(pathinfo($source, PATHINFO_EXTENSION)) === 'png') return ['source'=>$relative,'destination'=>$relative,'status'=>'skipped'];
    $canonical = sidecar($source);
    $destination = substr($source, 0, strrpos($source, '.')) . '.png';
    $newRelative = substr($destination, strlen(root()) + 1);
    if (file_exists($destination) || is_link($destination)) fail('Un PNG existe déjà : aucun fichier remplacé.', 409);
    $originalHash = hash_file('sha256', $source);
    if ($originalHash === false) fail('Image source illisible.');
    $updates = []; $stages = []; $backups = []; $published = false; $sourceBackup = null; $sourceRemoved = false; $committed = false; $preserveRecovery = false;
    $temporary = tempnam(dirname($source), '.annotation-tmp-png-');
    if ($temporary === false) fail('Impossible de préparer la conversion.', 500);
    try {
        convert_uploaded_image($source, 'png', $temporary);
        $annotation = null;
        $legacy = $source . '.json';
        if (is_file($canonical)) $annotation = read_json($canonical);
        elseif (is_link($legacy)) fail('Ancien sidecar symbolique interdit.', 409);
        elseif (is_file($legacy)) $annotation = read_json($legacy);
        if ($annotation !== null) {
            if (is_composer_annotation($annotation)) {
                import_composer_annotation($annotation, $source);
                if (array_key_exists('image', $annotation)) $annotation['image'] = basename($destination);
            } else {
                validate_annotation($annotation, $source);
                $annotation['image'] = basename($destination);
                validate_annotation($annotation, $destination);
            }
            $updates[$canonical] = png_conversion_json($annotation);
        }
        $statePath = state_path(); $state = state_read();
        foreach (['last_image','last_annotation'] as $key) if (($state[$key] ?? null) === $relative) $state[$key] = $newRelative;
        $state['annotated'] = array_map(fn($path)=>$path === $relative ? $newRelative : $path, $state['annotated'] ?? []);
        $state['dataset_root'] = root(); $state['updated_at'] = date(DATE_ATOM);
        $images = array_map(fn($path)=>$path === $relative ? $newRelative : $path, $_SESSION['images'] ?? []);
        if (!in_array($newRelative, $images, true)) $images[] = $newRelative;
        sort($images, SORT_NATURAL);
        $last = array_search($state['last_image'] ?? '', $images, true);
        if ($last !== false) $state['current_index'] = $last;
        $updates[$statePath] = png_conversion_json($state);

        $indexPath = annotator_index_path();
        if (is_file($indexPath)) {
            if (!annotator_index_owned($indexPath)) fail('L’index externe est conservé : conversion refusée pour éviter des références périmées.', 409);
            $document = read_json($indexPath); $found = false;
            $imageSpec = ['path'=>$newRelative,'bytes'=>filesize($temporary),'sha256'=>hash_file('sha256',$temporary)];
            $annotationSpec = $annotation === null ? null : ['path'=>substr($canonical,strlen(root())+1),'bytes'=>strlen($updates[$canonical]),
                'sha256'=>hash('sha256',$updates[$canonical]),'format'=>is_composer_annotation($annotation)?'composer_detection':'mimir_annotation'];
            foreach ($document['profiles'] as &$profile) {
                if (!is_array($profile['splits'] ?? null)) fail('Partitions de l’index invalides.',409);
                foreach ($profile['splits'] as &$entries) {
                    if (!is_array($entries) || !array_is_list($entries)) fail('Partition de l’index invalide.',409);
                    foreach ($entries as &$entry) if (($entry['path'] ?? null) === $relative) {
                        if (isset($entry['annotation']['path']) && ($annotationSpec === null || $entry['annotation']['path'] !== $annotationSpec['path']))
                            fail('L’annotation indexée utilise un chemin personnalisé : conversion refusée.',409);
                        $entry = array_replace($entry,$imageSpec);
                        if ($annotationSpec !== null) $entry['annotation'] = $annotationSpec;
                        $found = true;
                    }
                    unset($entry);
                }
                unset($entries);
            }
            unset($profile);
            if (!$found) {
                if ($annotationSpec !== null) $imageSpec['annotation'] = $annotationSpec;
                $document['profiles']['annotations']['splits']['train'][] = $imageSpec;
            }
            $indexBytes = png_conversion_json($document);
            if (strlen($indexBytes) > 8 * 1024 * 1024) fail('L’index dépasse la limite de 8 Mio.',413);
            $updates[$indexPath] = $indexBytes;
        }
        // Stage all metadata and reserve exact backups before touching sources.
        foreach ($updates as $path=>$bytes) {
            $stages[$path] = png_conversion_stage($path,$bytes);
            $backups[$path] = null;
            if (is_file($path)) {
                $backup = $path . '.repair-' . bin2hex(random_bytes(6)) . '.bak';
                if (!link($path,$backup)) fail('Sauvegarde des métadonnées impossible.',500);
                $backups[$path] = $backup;
            }
        }
        clearstatcache(true,$source);
        if (is_link($source) || hash_file('sha256',$source) !== $originalHash) fail('L’image source a changé pendant la conversion.',409);
        $sourceBackup = $source . '.converted-' . bin2hex(random_bytes(6)) . '.bak';
        if (!link($source,$sourceBackup)) fail('Impossible de conserver l’original.',500);
        if (!link($temporary,$destination)) fail('Impossible de publier le PNG sans écraser un fichier.',409);
        $published = true;
        foreach ($stages as $path=>$stage) {
            if (!rename($stage,$path)) fail('Impossible de publier les métadonnées PNG.',500);
            $stages[$path] = null;
        }
        if (!unlink($source)) fail('Impossible de retirer la source après sauvegarde.',500);
        $sourceRemoved = true;
        $_SESSION['images'] = $images;
        $masks = $_SESSION['mask_links'] ?? [];
        if (isset($masks[$relative])) { $masks[$newRelative] = $masks[$relative]; unset($masks[$relative]); }
        $_SESSION['mask_links'] = $masks;
        $committed = true;
        return ['source'=>$relative,'destination'=>$newRelative,'status'=>'converted'];
    } catch (Throwable $e) {
        $rollbackErrors = [];
        if ($sourceRemoved && !file_exists($source) && $sourceBackup !== null && !@link($sourceBackup,$source)) $rollbackErrors[] = 'source';
        foreach (array_reverse(array_keys($updates)) as $path) {
            if (array_key_exists($path,$stages) && $stages[$path] === null) {
                if (($backups[$path] ?? null) !== null) { if (!@rename($backups[$path],$path)) $rollbackErrors[] = basename($path); }
                elseif (file_exists($path) && !@unlink($path)) $rollbackErrors[] = basename($path);
            }
        }
        if ($published && file_exists($destination) && !@unlink($destination)) $rollbackErrors[] = 'PNG';
        if ($rollbackErrors) { $preserveRecovery = true; throw new RuntimeException($e->getMessage() . ' Restauration à vérifier : ' . implode(', ',$rollbackErrors)); }
        throw $e;
    } finally {
        if (is_file($temporary)) unlink($temporary);
        foreach ($stages as $stage) if (is_string($stage) && is_file($stage)) unlink($stage);
        // Keep annotation/source backups on success; administrative metadata
        // backups are transient and never become dataset media.
        foreach ($backups as $path=>$backup) if (!$preserveRecovery && is_string($backup) && is_file($backup) && (!$committed || $path !== $canonical)) unlink($backup);
        if (!$committed && !$preserveRecovery && is_string($sourceBackup) && is_file($sourceBackup)) unlink($sourceBackup);
    }
}
