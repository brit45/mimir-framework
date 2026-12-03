<?php
require dirname(__DIR__) . '/config.php';

function png_job_view(array $job, bool $details = false): array {
    $value = ['root'=>$job['root'],'job_id'=>$job['job_id'],'total'=>count($job['files']),
        'processed'=>$job['processed'],'converted'=>$job['converted'],'skipped'=>$job['skipped'],'failed'=>$job['failed'],
        'current'=>$job['current'],'result'=>$job['result'],'cancelled'=>$job['cancelled'],
        'done'=>$job['cancelled'] || $job['processed'] >= count($job['files']),'preserved'=>$job['preserved']];
    if ($details) $value += ['files'=>$job['files'],'renamed'=>$job['renamed'],'errors'=>$job['errors']];
    return $value;
}

api(function ($data) {
    $action = $data['action'] ?? 'status';
    if (!in_array($action,['plan','step','status','cancel'],true)) fail('Action de conversion invalide.');
    $job = $_SESSION['png_conversion'] ?? null;
    if ($job !== null && ($job['root'] ?? null) !== root()) $job = null;
    if ($action === 'status') return $job === null ? ['job'=>null] : png_job_view($job,true);
    if ($action === 'plan') {
        if ($job !== null && $job['processed'] < count($job['files']) && !($data['restart'] ?? false)) {
            $job['cancelled'] = false;
        } else {
            $plan = with_lock(fn()=>png_conversion_plan());
            $job = ['root'=>root(),'job_id'=>bin2hex(random_bytes(16)),'files'=>$plan['files'],'preserved'=>$plan['preserved'],
                'processed'=>0,'converted'=>0,'skipped'=>0,'failed'=>0,'current'=>'','result'=>null,
                'cancelled'=>false,'renamed'=>[],'errors'=>[]];
        }
        $_SESSION['png_conversion'] = $job;
        return png_job_view($job,true);
    }
    if ($job === null || !is_string($data['job_id'] ?? null) || !hash_equals($job['job_id'],$data['job_id'])) fail('Conversion introuvable ou remplacée. Relancez la conversion.',409);
    if ($action === 'cancel') {
        $job['cancelled'] = true; $_SESSION['png_conversion'] = $job;
        return png_job_view($job,true);
    }
    if (!is_int($data['processed'] ?? null) || $data['processed'] < 0) fail('Curseur de conversion invalide.');
    // A lost HTTP response may be retried without converting the next file.
    if ($data['processed'] < $job['processed']) return png_job_view($job);
    if ($data['processed'] > $job['processed']) fail('La conversion a progressé dans un autre onglet. Actualisez son état.',409);
    if ($job['cancelled'] || $job['processed'] >= count($job['files'])) return png_job_view($job);
    $relative = $job['files'][$job['processed']];
    try {
        $result = with_lock(fn()=>convert_dataset_image_png($relative));
    } catch (Throwable $e) {
        http_response_code(200);
        $result = ['source'=>$relative,'destination'=>$relative,'status'=>'failed','error'=>$e->getMessage()];
    }
    $job['processed']++; $job['current'] = $relative; $job['result'] = $result;
    if ($result['status'] === 'converted') { $job['converted']++; $job['renamed'][$relative] = $result['destination']; }
    elseif ($result['status'] === 'skipped') $job['skipped']++;
    else { $job['failed']++; $job['errors'][] = ['source'=>$relative,'error'=>$result['error']]; }
    $_SESSION['png_conversion'] = $job;
    return png_job_view($job);
});
