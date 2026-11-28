# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>, Yifan Lu <yifan_lu@sjtu.edu.cn>
# License: TDG-Attribution-NonCommercial-NoDistrib


from collections import OrderedDict
import os

import numpy as np
from shapely.geometry import Polygon

def voc_ap(rec, prec):
    """
    VOC 2010 Average Precision.
    """
    rec.insert(0, 0.0)
    rec.append(1.0)
    mrec = rec[:]

    prec.insert(0, 0.0)
    prec.append(0.0)
    mpre = prec[:]

    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    i_list = []
    for i in range(1, len(mrec)):
        if mrec[i] != mrec[i - 1]:
            i_list.append(i)

    ap = 0.0
    for i in i_list:
        ap += ((mrec[i] - mrec[i - 1]) * mpre[i])
    return ap, mrec, mpre

def convert_format(boxes_array):
    """
    Convert boxes array to shapely.geometry.Polygon format.
    Parameters
    ----------
    boxes_array : np.ndarray
        (N, 8, 3): the first 4 corners go around one horizontal face of the box.

    Returns
    -------
        list of converted shapely.geometry.Polygon object.

    """
    polygons = [Polygon([(box[i, 0], box[i, 1]) for i in range(4)]) for box in
                boxes_array]
    return np.array(polygons)

def box_2_polygon(box_array):
    return Polygon([(box_array[i, 0], box_array[i, 1]) for i in range(4)])

def compute_iou(box, boxes):
    """
    Compute iou between box and boxes list
    Parameters
    ----------
    box : shapely.geometry.Polygon
        Bounding box Polygon.

    boxes : list
        List of shapely.geometry.Polygon.

    Returns
    -------
    iou : np.ndarray
        Array of iou between box and boxes.

    """
    # Calculate intersection areas
    # if np.any(np.array([box.union(b).area for b in boxes])==0):
    #     print('debug')
    iou = [box.intersection(b).area / box.union(b).area for b in boxes]

    return np.array(iou, dtype=np.float32)

def compute_iou_3d(box, boxes):
    """
    3D IoU between one box and a list of boxes, all (8, 3) corner arrays of upright boxes (yaw only): the
    footprint is the polygon of the first 4 corners, the height range is the min / max z of all 8 corners.
    """
    poly, z0, z1 = box_2_polygon(box), box[:, 2].min(), box[:, 2].max()
    vol = poly.area * (z1 - z0)
    ious = []
    for b in boxes:
        pb, b0, b1 = box_2_polygon(b), b[:, 2].min(), b[:, 2].max()
        inter = poly.intersection(pb).area * max(0.0, min(z1, b1) - max(z0, b0))
        union = vol + pb.area * (b1 - b0) - inter
        ious.append(inter / union if union > 0 else 0.0)
    return np.array(ious, dtype=np.float32)


def caluclate_tp_fp(det_boxes, det_score, gt_boxes, result_stat, iou_thresh):
    """
    Calculate the true positive and false positive numbers of the current
    frames.

    Parameters
    ----------
    det_boxes : numpy.ndarray
        The detection bounding box corners, shape (N, 8, 3). IoU is the 3D IoU (footprint x height).
    det_score : numpy.ndarray
        The confidence score for each preditect bounding box.
    gt_boxes : numpy.ndarray
        The groundtruth bounding box.
    result_stat: dict
        A dictionary contains fp, tp and gt number.
    iou_thresh : float
        The iou thresh.
    """
    # fp, tp and gt in the current frame
    fp = []
    tp = []
    gt = gt_boxes.shape[0]
    if det_boxes is not None:
        # sort the prediction bounding box by score
        score_order_descend = np.argsort(-det_score)
        det_score = det_score[score_order_descend] # from high to low
        gt_list = [np.asarray(b, dtype=float) for b in gt_boxes]

        # match prediction and gt bounding box (3D IoU)
        for i in range(score_order_descend.shape[0]):
            det_box = np.asarray(det_boxes[score_order_descend[i]], dtype=float)
            ious = compute_iou_3d(det_box, gt_list) if gt_list else np.array([])

            if len(gt_list) == 0 or np.max(ious) < iou_thresh:
                fp.append(1)
                tp.append(0)
                continue

            fp.append(0)
            tp.append(1)

            gt_index = int(np.argmax(ious))
            gt_list.pop(gt_index)

        result_stat[iou_thresh]['score'] += det_score.tolist()

    result_stat[iou_thresh]['fp'] += fp
    result_stat[iou_thresh]['tp'] += tp
    result_stat[iou_thresh]['gt'] += gt


def calculate_ap(result_stat, iou, global_sort_detections):
    """
    Calculate the average precision and recall, and save them into a txt.

    Parameters
    ----------
    result_stat : dict
        A dictionary contains fp, tp and gt number.
        
    iou : float
        The threshold of iou.

    global_sort_detections : bool
        Whether to sort the detection results globally.
    """
    iou_5 = result_stat[iou]

    if global_sort_detections:
        fp = np.array(iou_5['fp'])
        tp = np.array(iou_5['tp'])
        score = np.array(iou_5['score'])

        assert len(fp) == len(tp) and len(tp) == len(score)
        sorted_index = np.argsort(-score)
        fp = fp[sorted_index].tolist()
        tp = tp[sorted_index].tolist()
        
    else:
        fp = iou_5['fp']
        tp = iou_5['tp']
        assert len(fp) == len(tp)

    gt_total = iou_5['gt']

    cumsum = 0
    for idx, val in enumerate(fp):
        fp[idx] += cumsum
        cumsum += val

    cumsum = 0
    for idx, val in enumerate(tp):
        tp[idx] += cumsum
        cumsum += val

    rec = tp[:]
    for idx, val in enumerate(tp):
        if gt_total == 0:
            rec[idx] = 0
        else:
            rec[idx] = float(tp[idx]) / gt_total

    prec = tp[:]
    for idx, val in enumerate(tp):
        total_pos = fp[idx] + tp[idx]
        if total_pos == 0:
            prec[idx] = 0
        else:
            prec[idx] = float(tp[idx]) / total_pos

    ap, mrec, mprec = voc_ap(rec[:], prec[:])

    return ap, mrec, mprec


def new_stat():
    """Empty tp/fp/gt/score record for one class (or one class at one IoU threshold)."""
    return {'tp': [], 'fp': [], 'gt': 0, 'score': []}


def calculate_point_tp_fp(det_points, det_score, gt_points, stat, dist_thresh=2.0, match_state=False):
    """
    Match point detections (traffic lights, stop signs) to the ground truth of the current frame by distance.

    Parameters
    ----------
    det_points : array-like, (N, 3) [x, y, z] or, with match_state, (N, 4) [x, y, z, state], world frame (m).
    det_score : array-like, (N,) confidence of each detection.
    gt_points : numpy.ndarray, ground truth in the same format.
    stat : dict from new_stat(), updated in place.
    dist_thresh : float, a detection is a true positive if an unmatched ground-truth point is within this
        distance (3D, meters) and, with match_state, has the same state.
    """
    dim = 4 if match_state else 3
    gt = np.asarray(gt_points, dtype=float).reshape(-1, dim)
    det = np.asarray(det_points if det_points is not None else [], dtype=float).reshape(-1, dim)
    score = np.asarray(det_score if det_score is not None else np.ones(len(det)), dtype=float).reshape(-1)
    if len(score) != len(det):
        score = np.ones(len(det))
    free = np.ones(len(gt), dtype=bool)
    tp, fp = [], []
    for i in np.argsort(-score):
        ok = free.copy()
        if match_state:
            ok &= gt[:, 3] == det[i, 3]
        d = np.linalg.norm(gt[:, :3] - det[i, :3], axis=1) if len(gt) else np.array([])
        d = np.where(ok, d, np.inf)
        if len(d) and d.min() <= dist_thresh:
            free[int(np.argmin(d))] = False
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    stat['tp'] += tp
    stat['fp'] += fp
    stat['score'] += score[np.argsort(-score)].tolist()
    stat['gt'] += len(gt)


def _ap_or_none(stat, global_sort_detections=True):
    """AP of one stat record, or None when the class never appeared within range (AP undefined)."""
    if stat['gt'] == 0:
        return None
    return calculate_ap({'s': {k: (list(v) if isinstance(v, list) else v) for k, v in stat.items()}}, 's',
                        global_sort_detections)[0]


def _fmt(v):
    return 'n/a' if v is None else '%.3f' % v


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def eval_final_results(result_stat, global_sort_detections, class_stats=None, bonus_stats=None):
    dump_dict = {}

    ap_30, mrec_30, mpre_30 = calculate_ap(result_stat, 0.30, global_sort_detections)
    ap_50, mrec_50, mpre_50 = calculate_ap(result_stat, 0.50, global_sort_detections)
    ap_70, mrec_70, mpre_70 = calculate_ap(result_stat, 0.70, global_sort_detections)

    dump_dict.update({'ap_30': ap_30,
                      'ap_50': ap_50,
                      'ap_70': ap_70,
                      'mpre_30': mpre_30,
                      'mpre_50': mpre_50,
                      'mpre_70': mpre_70,
                      'mrec_30': mrec_30,
                      'mrec_50': mrec_50,
                      'mrec_70': mrec_70,
                      })

    print("\nTotal object instances: %d" % result_stat[0.3]['gt'])

    print('\n=========================================\n'
          'The Average Precision at IOU 0.3 is %.2f, \n'
          'The Average Precision at IOU 0.5 is %.2f, \n'
          'The Average Precision at IOU 0.7 is %.2f. \n'
          '=========================================\n' % (ap_30, ap_50, ap_70))

    if class_stats is not None:
        # Per class: AP averaged over IoU 0.3 / 0.5 / 0.7. Leaderboard rank: mandatory mAP, then bonus mAP.
        per_class = {name: _mean([_ap_or_none(st[iou], global_sort_detections) for iou in (0.3, 0.5, 0.7)])
                     for name, st in class_stats.items()}
        print('Vehicle AP (mean over IoU 0.3/0.5/0.7): %s' % _fmt(per_class.get('vehicle')))
        print('Pedestrian AP (mean over IoU 0.3/0.5/0.7): %s' % _fmt(per_class.get('pedestrian')))
        print('Mandatory mAP (vehicle, pedestrian): %s' % _fmt(_mean(per_class.values())))
        dump_dict['class_ap'] = per_class
    if bonus_stats is not None:
        tl = _ap_or_none(bonus_stats['traffic_light'], global_sort_detections)
        ss = _ap_or_none(bonus_stats['stop_sign'], global_sort_detections)
        print('Traffic light AP (bonus; within 2 m and correct state): %s' % _fmt(tl))
        print('Stop sign AP (bonus; within 2 m): %s' % _fmt(ss))
        print('Bonus mAP (traffic light, stop sign): %s' % _fmt(_mean([tl, ss])))
        print('=========================================')
        dump_dict.update({'traffic_light_ap': tl, 'stop_sign_ap': ss})