import type {
  ClassifierEvalData,
  NerEvalData,
  ExhibitEvalData,
} from "@/lib/model-metrics-types";
import { FINAL_CLASSIFIER_F1, VALIDATION_CLASSIFIER_F1 } from "../classifier-f1";

export const classifierEvalData: ClassifierEvalData = {
  abbreviations: ["FM", "TOC", "BDY", "SIG", "BM"],
  models: [
    {
      id: "crf-typesafe-val",
      title: "Validation metrics",
      badge: "CRF + TypeSafe",
      layout: "accordion",
      summary: {
        accuracy: 0.9815817109621132,
        precision: 0.9666234447247735,
        recall: 0.977302155826002,
        f1: VALIDATION_CLASSIFIER_F1,
      },
      confusionMatrix: [
        [139, 1, 0, 0, 0],
        [5, 480, 8, 0, 0],
        [0, 0, 9016, 8, 156],
        [0, 0, 0, 192, 9],
        [0, 0, 37, 4, 2324],
      ],
      matrixCaption: "CRF + TypeSafe validation confusion matrix",
      perClassCaption: "CRF + TypeSafe validation per-class metrics",
    },
    {
      id: "crf-typesafe-final-test",
      title: "Final test metrics",
      badge: "Final CRF + TypeSafe",
      layout: "card",
      summary: {
        accuracy: 0.9967031060211695,
        precision: 0.9884518410138365,
        recall: 0.992414325340019,
        f1: FINAL_CLASSIFIER_F1,
      },
      confusionMatrix: [
        [138, 1, 0, 0, 0],
        [3, 408, 0, 0, 0],
        [0, 0, 8022, 1, 0],
        [0, 0, 0, 162, 2],
        [0, 0, 27, 4, 2758],
      ],
      matrixCaption: "Final CRF + TypeSafe test confusion matrix",
      perClassCaption: "Final CRF + TypeSafe test per-class metrics",
    },
  ],
};

export const nerEvalData: NerEvalData = {
  summary: {
    strict: {
      precision: 0.9981962481962482,
      recall: 0.9989169675090253,
      f1: 0.9985564778058463,
    },
    lenient: {
      precision: 0.9992784992784993,
      recall: 1.0,
      f1: 0.9996391194514616,
    },
  },
  perEntity: {
    strict: {
      ARTICLE: {
        precision: 1.0,
        recall: 1.0,
        f1: 1.0,
      },
      SECTION: {
        precision: 0.9982502187226596,
        recall: 0.9986870897155361,
        f1: 0.9984686064318529,
      },
      PAGE: {
        precision: 0.9978749241044323,
        recall: 0.9990881458966565,
        f1: 0.9984811664641555,
      },
    },
    lenient: {
      ARTICLE: {
        precision: 1.0,
        recall: 1.0,
        f1: 1.0,
      },
      SECTION: {
        precision: 0.9995625546806649,
        recall: 1.0,
        f1: 0.9997812294902646,
      },
      PAGE: {
        precision: 0.9987856709168185,
        recall: 1.0,
        f1: 0.9993924665856623,
      },
    },
  },
  boundaries: {
    ARTICLE: {
      B: 1.0,
      I: 1.0,
      E: 1.0,
    },
    SECTION: {
      B: 0.9997812294902646,
      I: 0.9994131455399061,
      E: 0.9986873769415884,
    },
    PAGE: {
      B: 0.9971883786316776,
      I: 0.9971883786316776,
      E: 0.9971883786316776,
      S: 0.9987311944897589,
    },
  },
};

export const exhibitEvalData: ExhibitEvalData = {
  summary: {
    accuracy: 0.9723788049605412,
    precision: 0.9974009096816114,
    recall: 0.9715189873417721,
    f1: 0.9842898364860532,
    roc_auc: 0.9960948714602635,
  },
  confusionMatrix: [
    [190, 4],
    [45, 1535],
  ],
};
