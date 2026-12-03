<?php
require dirname(__DIR__) . '/config.php';
api(function ($d) {
    $image = image_path($d['image'] ?? '');
    if (media_kind($image) !== 'image') fail('Le détourage nécessite une image.');
    $bbox = $d['bbox'] ?? null;
    if (!is_array($bbox) || !array_is_list($bbox) || count($bbox) !== 4) fail('Boîte de détourage invalide.');
    foreach ($bbox as $coordinate) if (!is_numeric($coordinate) || !is_finite((float)$coordinate) || $coordinate < 0 || $coordinate > 1) fail('Coordonnée de boîte invalide.');
    $bbox = array_map('floatval', $bbox);
    if ($bbox[0] >= $bbox[2] || $bbox[1] >= $bbox[3]) fail('Boîte de détourage vide ou inversée.');
    return segment_image_bbox($image, $bbox);
});
