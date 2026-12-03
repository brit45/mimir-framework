<?php
require dirname(__DIR__) . '/config.php';
api(function ($d) {
    $image = image_path($d['image'] ?? ''); $p = sidecar($image); $exists = is_file($p);
    $a = $exists ? read_json($p) : blank_annotation($image);
    // Never silently turn an unrelated JSON into an annotation.
    if ($exists && is_composer_annotation($a)) $a = import_composer_annotation($a, $image);
    elseif ($exists) validate_annotation($a, $image);
    $info = media_info($image);
    if (in_array($info['kind'], ['audio','video'], true)) $info += probe_media($image);
    if (!$exists) {
        $a = prefill_annotation($a, $image, $info);
        if ($info['kind'] === 'image') $a = detect_image_text($a, $image, $info);
    }
    return ['media'=>$info,'annotation'=>$a, 'exists'=>$exists, 'revision'=>$exists ? hash_file('sha256',$p) : null];
});
