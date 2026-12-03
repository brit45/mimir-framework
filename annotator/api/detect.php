<?php
require dirname(__DIR__) . '/config.php';
api(function ($d) {
    $image = image_path($d['image'] ?? ''); $info = media_info($image);
    $a = prefill_annotation(blank_annotation($image), $image, $info);
    $path = sidecar($image);
    if (is_file($path)) {
        $source = read_json($path);
        if (is_composer_annotation($source)) $a = import_composer_annotation($source, $image);
    }
    if ($info['kind'] === 'image') {
        $a = detect_image_text($a, $image, $info);
        $a = detect_image_vision($a, $image, $info, decode_vision_preview($d));
    }
    return ['annotation'=>$a, 'media'=>$info];
});
