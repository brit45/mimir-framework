<?php
// Called under the dataset lock. Never replace an index owned by another tool.
function annotator_index_path(): string
{
    $path = root() . '/dataset.index.json';
    if (is_link($path) || (file_exists($path) && !is_file($path))) fail('L’index cible doit être un fichier ordinaire.', 409);
    return $path;
}
function annotator_index_owned(string $path): bool
{
    if (!is_file($path)) return true;
    $document = read_json($path);
    return ($document['schema'] ?? null) === 'mimir.dataset_index' &&
        ($document['producer'] ?? null) === 'mimir.annotator' && ($document['version'] ?? null) === 1 &&
        ($document['profiles']['annotations']['format'] ?? null) === 'annotated_images_v1';
}
function annotator_index_file(string $relative): array
{
    $path = root() . '/' . $relative;
    $real = realpath($path);
    if (!$real || !inside($real, root()) || !is_file($real)) fail('Fichier inaccessible pour l’index : ' . $relative);
    if (filesize($path) <= 0) fail('Un fichier vide ne peut pas être indexé : ' . $relative, 409);
    $hash = hash_file('sha256', $path);
    if ($hash === false) fail('Empreinte impossible : ' . $relative, 500);
    return ['path'=>$relative, 'bytes'=>filesize($path), 'sha256'=>$hash];
}
function annotator_index_annotation(string $relative): ?array
{
    $image = image_path($relative); $path = sidecar($image);
    if (!is_file($path)) return null;
    $entry = annotator_index_file(substr($path, strlen(root()) + 1));
    $entry['format'] = is_composer_annotation(read_json($path)) ? 'composer_detection' : 'mimir_annotation';
    return $entry;
}
function write_annotator_index(string $path, array $document): void
{
    $encoded = json_encode($document, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_THROW_ON_ERROR);
    if (strlen($encoded) + 1 > 8 * 1024 * 1024) fail('L’index dépasse la limite de 8 Mio du lecteur Mímir. Répartissez les données en plusieurs datasets.', 413);
    atomic_write($path, $document);
}
function compose_annotator_index(array $images, array $maskLinks = []): array
{
    $path = annotator_index_path();
    if (!annotator_index_owned($path)) return ['written'=>false, 'warning'=>'Index existant conservé : il appartient à un autre outil.'];
    $document = is_file($path) ? read_json($path) : ['schema'=>'mimir.dataset_index','version'=>1,
        'producer'=>'mimir.annotator','default_profile'=>'annotations','profiles'=>[]];
    $previousSplits = [];
    foreach ($document['profiles']['annotations']['splits'] ?? [] as $split => $files) {
        if (!in_array($split, ['train','validation','test'], true) || !is_array($files)) fail('Partition invalide dans l’index existant.', 409);
        foreach ($files as $file) {
            $name = $file['path'] ?? null;
            if (!is_string($name) || isset($previousSplits[$name])) fail('Entrée dupliquée ou invalide dans l’index existant.', 409);
            $previousSplits[$name] = $split;
        }
    }
    $splits = ['train'=>[],'validation'=>[],'test'=>[]]; $mediaSplits = $splits;
    foreach ($document['profiles']['media']['splits'] ?? [] as $split => $files) {
        if (!in_array($split, ['train','validation','test'], true)) fail('Partition média invalide.');
        foreach ($files as $file) $previousSplits[$file['path']] = $split;
    }
    foreach ($images as $relative) {
        $entry = annotator_index_file($relative);
        $annotation = annotator_index_annotation($relative);
        if ($annotation !== null) $entry['annotation'] = $annotation;
        $masks = $maskLinks[$relative] ?? [];
        if (count($masks) === 1) $entry['mask'] = annotator_index_file($masks[0]);
        elseif (count($masks) > 1) $entry['mask_candidates'] = array_values($masks);
        if (media_kind($relative) === 'image') $splits[$previousSplits[$relative] ?? 'train'][] = $entry;
        else { $entry['media_type'] = media_kind($relative); $mediaSplits[$previousSplits[$relative] ?? 'train'][] = $entry; }
    }
    $document['profiles']['annotations'] = array_replace($document['profiles']['annotations'] ?? [], [
        'format'=>'annotated_images_v1','annotation_schema'=>'mimir.image_annotation',
        'class_names'=>composer_class_names(),
        'split_policy'=>($splits['validation'] || $splits['test']) ? 'preserve_existing_new_train' : 'all_train', 'splits'=>$splits]);
    $document['profiles']['media'] = ['format'=>'annotated_media_v1','splits'=>$mediaSplits];
    write_annotator_index($path, $document);
    return ['written'=>true,'path'=>'dataset.index.json','profile'=>'annotations','items'=>count($images)];
}
function refresh_annotator_index_annotation(string $relative): array
{
    $path = annotator_index_path();
    if (!is_file($path)) return compose_annotator_index($_SESSION['images'] ?? [], $_SESSION['mask_links'] ?? []);
    if (!annotator_index_owned($path)) return ['written'=>false,'warning'=>'Index existant conservé : il appartient à un autre outil.'];
    $document = read_json($path);
    foreach ($document['profiles'] as &$profile) foreach ($profile['splits'] as &$entries) {
        foreach ($entries as &$entry) if ($entry['path'] === $relative) {
            $entry['annotation'] = annotator_index_annotation($relative);
            write_annotator_index($path, $document);
            return ['written'=>true,'path'=>'dataset.index.json','profile'=>'annotations'];
        }
        unset($entry);
    }
    unset($entries);
    return compose_annotator_index($_SESSION['images'] ?? [], $_SESSION['mask_links'] ?? []);
}
