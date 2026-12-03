<?php
require dirname(__DIR__) . '/config.php';
api(function ($d) {
    $image = image_path($d['image'] ?? '');
    if (media_kind($image) !== 'image') fail('Le positionnement du squelette nécessite une image.');
    $info = media_info($image, false);
    if (!isset($info['width'], $info['height'])) fail('Dimensions de l’image introuvables.');
    if ($info['width'] * $info['height'] > 20000000) fail('Image trop grande pour l’assistance locale (maximum 20 mégapixels).', 413);
    $imageBytes = decode_vision_preview($d);
    $bbox = $d['bbox'] ?? null;
    if (!is_array($bbox) || !array_is_list($bbox) || count($bbox) !== 4) fail('Boîte du personnage invalide.');
    foreach ($bbox as $coordinate) if (!is_numeric($coordinate) || !is_finite((float)$coordinate) || $coordinate < 0 || $coordinate > 1) fail('Coordonnée de boîte invalide.');
    $bbox = array_map('floatval', $bbox);
    if ($bbox[0] >= $bbox[2] || $bbox[1] >= $bbox[3]) fail('Boîte du personnage vide ou inversée.');
    $names = $d['points'] ?? null;
    if (!is_array($names) || !array_is_list($names) || !$names || count($names) > 100) fail('Liste de points du squelette invalide.');
    foreach ($names as $name) if (!is_string($name) || trim($name) === '' || strlen($name) > 160) fail('Nom de point vide ou trop long.');
    if (count(array_unique($names)) !== count($names)) fail('Les noms des points doivent être uniques.');
    return suggest_skeleton_positions($image, $bbox, $names, $imageBytes);
});
