# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/alphaend-labs/alpha-kernel/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                                                                     |    Stmts |     Miss |   Cover |   Missing |
|----------------------------------------------------------------------------------------- | -------: | -------: | ------: | --------: |
| packages/factor-kernel/src/factor\_kernel/\_\_init\_\_.py                                |        1 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/api.py                                         |       12 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/artifact\_schemas/\_\_init\_\_.py              |       30 |        1 |     97% |        52 |
| packages/factor-kernel/src/factor\_kernel/backtest.py                                    |      164 |       22 |     87% |50, 60, 89, 94, 98, 108, 111, 142, 150-157, 168-171, 288, 295, 298, 304, 317, 329 |
| packages/factor-kernel/src/factor\_kernel/backtest\_api/\_\_init\_\_.py                  |        5 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/backtest\_api/contracts.py                     |      195 |       26 |     87% |53, 57, 60, 67, 101, 103, 105, 147, 149, 151, 153, 155, 157, 159, 161, 163, 165, 167, 171, 175, 278, 280, 282, 284, 286, 288 |
| packages/factor-kernel/src/factor\_kernel/backtest\_api/post\_open.py                    |      291 |       31 |     89% |59, 65, 79, 95, 97, 99, 125, 132, 141, 143, 152, 157, 159, 176, 184, 190, 218, 225, 228, 236, 238, 240, 243, 258, 268, 295, 316, 405, 470, 520, 533 |
| packages/factor-kernel/src/factor\_kernel/backtest\_api/qlib\_position.py                |        4 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/backtest\_api/reconciliation.py                |       72 |        7 |     90% |24, 30, 34, 67, 72, 80, 92 |
| packages/factor-kernel/src/factor\_kernel/backtest\_api/runner.py                        |      311 |       41 |     87% |49-59, 63, 69, 73, 160, 217, 264, 358, 378, 386, 448-454, 489, 491, 513-518, 541, 544-545, 589, 601, 605, 615, 642, 654, 704-706, 713, 716, 731, 757, 820 |
| packages/factor-kernel/src/factor\_kernel/config\_tree.py                                |      201 |        9 |     96% |21, 23, 29, 31, 54-55, 234, 389, 420 |
| packages/factor-kernel/src/factor\_kernel/conformance/\_\_init\_\_.py                    |        4 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/conformance/adapters.py                        |      121 |       14 |     88% |47, 52, 110, 115, 118, 128, 136, 141, 145, 147, 155, 237, 253, 257 |
| packages/factor-kernel/src/factor\_kernel/conformance/matrix\_harness.py                 |      598 |       42 |     93% |40, 42, 220-236, 289, 325, 559-573, 645-646, 669-670, 738-740, 745, 754-755, 778-779, 880, 882, 885, 889, 906-910, 990, 1075, 1140, 1211, 1213, 1500-1501, 1522 |
| packages/factor-kernel/src/factor\_kernel/conformance/reference\_oracles.py              |      187 |       20 |     89% |67, 72, 78-84, 140, 145, 158, 189, 207, 214-215, 219, 231, 273, 319, 331 |
| packages/factor-kernel/src/factor\_kernel/data/\_\_init\_\_.py                           |        0 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/data/config.py                                 |      129 |       25 |     81% |83-84, 115, 117, 121, 125-126, 135, 140, 145, 155, 171, 196, 211, 216, 218, 222, 227-235 |
| packages/factor-kernel/src/factor\_kernel/data/dolphindb\_factor\_parse.py               |       39 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/data/factor\_library.py                        |      420 |       71 |     83% |54, 189, 195, 221, 355-395, 428-429, 436, 443, 451-452, 554, 556, 666, 693, 703, 710, 768-777, 819, 834, 855, 874-875, 896-898, 904, 906, 928, 940, 976, 978, 980, 1057-1070 |
| packages/factor-kernel/src/factor\_kernel/data/factor\_panel.py                          |      304 |       31 |     90% |226, 374-395, 400-413, 489-496, 507-513, 568, 629-630, 670, 717-724, 760-763, 770, 841 |
| packages/factor-kernel/src/factor\_kernel/data/formula\_deduplicator.py                  |       80 |       13 |     84% |30, 88, 90, 94, 96, 101-104, 111, 113, 117, 121, 125, 127 |
| packages/factor-kernel/src/factor\_kernel/data/formula\_normalizer.py                    |      306 |       21 |     93% |144, 146, 148-149, 202, 224, 239, 353-354, 392, 415, 425, 429, 445, 447, 449, 460, 476, 488, 493, 527 |
| packages/factor-kernel/src/factor\_kernel/data/gtja191\_factors.py                       |       60 |        6 |     90% |96, 106-110, 122, 192, 194 |
| packages/factor-kernel/src/factor\_kernel/data/io.py                                     |       41 |        9 |     78% |15, 29, 42-47, 62, 66 |
| packages/factor-kernel/src/factor\_kernel/data/qlib.py                                   |       75 |       11 |     85% |33, 40-41, 48, 108, 137, 152, 159-160, 168, 178 |
| packages/factor-kernel/src/factor\_kernel/data/qlib\_canonical.py                        |      163 |       13 |     92% |146-152, 211, 218, 249, 256, 289, 329, 345-346, 376, 378, 491 |
| packages/factor-kernel/src/factor\_kernel/data/qlib\_public\_factors.py                  |       80 |       29 |     64% |78-124, 139-140, 148 |
| packages/factor-kernel/src/factor\_kernel/data/static\_executability.py                  |      349 |       51 |     85% |98, 108-117, 120-122, 235, 237, 247-248, 251, 255, 291, 308, 316, 318, 330, 335, 345, 347, 387, 410, 428, 452, 469, 485-494, 499-508, 511, 515, 527, 539, 554, 566, 594, 609, 614, 616, 618, 629, 631, 646, 649-655 |
| packages/factor-kernel/src/factor\_kernel/data/talib\_factors.py                         |       63 |       23 |     63% |37, 45-96, 103, 186-190 |
| packages/factor-kernel/src/factor\_kernel/data/unified\_factor\_catalog.py               |      275 |       29 |     89% |123, 157, 218, 222, 304, 313, 315, 319, 323, 327, 329, 331, 333, 337, 341, 345, 347, 355, 360, 374, 402, 489-490, 507, 512, 560, 598-600 |
| packages/factor-kernel/src/factor\_kernel/data/wq101\_factors.py                         |       44 |        3 |     93% | 40, 45-48 |
| packages/factor-kernel/src/factor\_kernel/factors/\_\_init\_\_.py                        |       20 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/backtest/\_\_init\_\_.py               |        4 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/backtest/portfolio.py                  |       30 |        1 |     97% |        93 |
| packages/factor-kernel/src/factor\_kernel/factors/backtest/portfolio\_analysis.py        |       37 |        3 |     92% |49, 122, 128 |
| packages/factor-kernel/src/factor\_kernel/factors/backtest/portfolio\_compare.py         |      167 |      100 |     40% |27, 54, 65, 154-307, 322, 352-385, 399-417, 423, 441-448, 457, 500-523, 527 |
| packages/factor-kernel/src/factor\_kernel/factors/backtest/portfolio\_visualize.py       |       22 |       22 |      0% |      3-62 |
| packages/factor-kernel/src/factor\_kernel/factors/eval/\_\_init\_\_.py                   |        6 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/eval/label\_check.py                   |      110 |       14 |     87% |40, 73, 115, 126, 150, 155, 200, 205, 212, 224, 261-276, 280 |
| packages/factor-kernel/src/factor\_kernel/factors/eval/layered.py                        |       36 |        4 |     89% |120, 129, 132-133 |
| packages/factor-kernel/src/factor\_kernel/factors/eval/performance.py                    |       83 |        5 |     94% |86, 114, 142, 152, 206 |
| packages/factor-kernel/src/factor\_kernel/factors/eval/reference\_compare.py             |      151 |       22 |     85% |73, 75, 85, 137-147, 192-202, 377-399, 403-408, 414, 426 |
| packages/factor-kernel/src/factor\_kernel/factors/eval/reports.py                        |       20 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/eval/signal.py                         |      132 |       18 |     86% |33, 91, 107, 146, 149-152, 156, 178, 182, 189, 213, 224-227, 253, 268, 278 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/\_\_init\_\_.py                   |        9 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/expr/capabilities.py                   |       77 |        5 |     94% |53, 94, 553, 574, 591 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/definedness.py                    |      168 |        2 |     99% |  150, 153 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/evaluator.py                      |     1402 |      108 |     92% |362, 432, 442, 606-607, 647, 649, 749-750, 786-794, 797, 898, 908, 1008, 1080, 1125, 1155, 1168-1170, 1172, 1177, 1193, 1215, 1221-1222, 1273, 1375, 1397-1402, 1426-1427, 1525, 1553-1554, 1582, 1588, 1611, 1644, 1656, 1685, 1695, 1703, 1787, 1829, 1851, 1876, 1907, 1915, 1942, 1968, 2012, 2201, 2220, 2234, 2249-2253, 2265, 2424, 2435-2444, 2489, 2561, 2604, 2723, 2778-2782, 2854, 2871, 2967-2968, 2977, 3148, 3189, 3207, 3210, 3222-3223, 3225, 3234-3235, 3237, 3246-3247, 3249, 3256, 3259-3263, 3279-3280, 3299, 3351 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/execution\_plan.py                |      678 |       51 |     92% |203-204, 309, 337, 638-639, 649-650, 657, 661-662, 680-682, 732, 735, 739, 837, 870-871, 929, 945, 955, 985, 1009, 1030, 1057, 1072, 1082, 1127, 1219, 1275, 1330, 1348-1349, 1352, 1388, 1417, 1435-1437, 1442, 1476-1494, 1564, 1566, 1578, 1604-1605, 1615, 1627 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/expression\_language.py           |       10 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/expr/field\_frame.py                   |       38 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/expr/matrix\_materializer.py           |      744 |       19 |     97% |169, 428, 443, 485, 527, 529, 560, 656, 662, 679, 701, 774, 808, 881, 936-937, 955, 1453, 1457 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/native\_operators.py              |       99 |       10 |     90% |69, 71, 127-130, 152, 166, 183-184 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/normalizer.py                     |      183 |        5 |     97% |157, 172, 243, 342, 366 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/numeric\_primitives.py            |       36 |        3 |     92% | 29-30, 62 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/operator\_plan.py                 |      100 |        3 |     97% |217, 227, 266 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/operators.py                      |      153 |       18 |     88% |96-97, 99-102, 104-105, 122, 133, 137, 141, 1072, 1075, 1078, 1082, 1084, 1143, 1163, 1168 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/pandas\_panel\_materializer.py    |       85 |        6 |     93% |74, 77, 96, 131, 166, 179 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/panel\_materializer.py            |       92 |        8 |     91% |16, 43, 48, 88, 126, 134, 144, 150 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/provider\_batch.py                |       36 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/expr/registry\_doc.py                  |       43 |        1 |     98% |       101 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/registry\_doc\_zh.py              |        2 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/expr/source\_profiles.py               |      206 |       17 |     92% |32, 34, 53, 105, 107, 132, 226, 261, 266, 310, 336, 359, 406-408, 432, 437 |
| packages/factor-kernel/src/factor\_kernel/factors/expr/translator.py                     |      289 |       45 |     84% |66, 69, 87, 94, 126, 142, 164, 180, 198, 200, 215, 230, 250, 262-277, 286, 303, 316, 319, 327, 333, 341, 351, 378, 395-399, 410, 416 |
| packages/factor-kernel/src/factor\_kernel/factors/external\_fields.py                    |      179 |        8 |     96% |56, 61, 64, 68, 72, 288, 298, 302 |
| packages/factor-kernel/src/factor\_kernel/factors/factor\_combination.py                 |      216 |       27 |     88% |43, 76, 79, 81, 94, 117, 119, 196, 200, 203, 213, 215, 240, 242, 262, 311, 313, 318, 497, 501, 506, 512, 516, 522, 533, 538, 543 |
| packages/factor-kernel/src/factor\_kernel/factors/factor\_matrix.py                      |       74 |       15 |     80% |36, 38, 40, 61, 81, 83, 95, 119, 121, 127-132 |
| packages/factor-kernel/src/factor\_kernel/factors/library/\_\_init\_\_.py                |        3 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/library/library.py                     |      129 |       13 |     90% |45, 50, 57, 68, 86-87, 133, 155, 164, 166, 201, 214-215 |
| packages/factor-kernel/src/factor\_kernel/factors/library/panel\_builders.py             |      138 |       24 |     83% |47, 51, 53-57, 68, 107-110, 143, 176, 183, 191, 206, 214-215, 218, 228, 242, 244, 249, 253, 274 |
| packages/factor-kernel/src/factor\_kernel/factors/library/prepare.py                     |       28 |        8 |     71% | 55-61, 65 |
| packages/factor-kernel/src/factor\_kernel/factors/neutralization.py                      |      486 |       36 |     93% |31, 33, 35, 54, 58, 62, 64, 66, 73, 128, 169, 173, 289, 292, 358, 422, 436, 454, 560, 577, 617-618, 643, 674, 679, 685, 688, 691, 695, 714, 718, 730, 736, 741, 746, 769 |
| packages/factor-kernel/src/factor\_kernel/factors/panel.py                               |      355 |       25 |     93% |102, 104, 108, 209, 300, 334, 341, 348, 361, 367, 405, 412, 431, 434, 438, 445-446, 513, 572, 580, 639-642, 721 |
| packages/factor-kernel/src/factor\_kernel/factors/sparse\_linear.py                      |      226 |       25 |     89% |40, 95, 97, 99, 103, 108, 115, 119, 173, 178, 180, 182, 184, 186, 204, 275, 341, 343, 352, 382, 415, 419, 429, 447, 454 |
| packages/factor-kernel/src/factor\_kernel/factors/specs.py                               |      553 |       46 |     92% |54, 59, 68, 93, 114, 144, 212, 221, 225, 229, 231-234, 238, 321, 327, 338, 341, 431, 504, 524-525, 562, 594, 634, 646, 674, 694, 697, 701, 709, 712, 721, 727, 734, 737, 747, 761, 765, 774, 889, 965, 991, 1010, 1075 |
| packages/factor-kernel/src/factor\_kernel/factors/tree\_boosting.py                      |      208 |       18 |     91% |26, 132, 134, 137, 139, 169, 270, 330, 332, 336, 347, 354, 377, 381, 407, 411, 476, 483 |
| packages/factor-kernel/src/factor\_kernel/factors/viz/\_\_init\_\_.py                    |        2 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/factors/viz/visualization.py                   |      232 |       22 |     91% |57, 68, 73, 108, 111, 135, 166, 177, 189, 192, 202-203, 227, 230, 321, 335, 357, 395-396, 423-427, 435 |
| packages/factor-kernel/src/factor\_kernel/formula\_language.py                           |        3 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/kernel\_capabilities.py                        |      114 |        4 |     96% |124, 190, 228-237 |
| packages/factor-kernel/src/factor\_kernel/metrics.py                                     |      162 |       12 |     93% |41, 86, 122, 143, 155, 193, 231, 290, 299, 345, 362, 370 |
| packages/factor-kernel/src/factor\_kernel/portfolio/\_\_init\_\_.py                      |       32 |        4 |     88% |112-114, 116-118 |
| packages/factor-kernel/src/factor\_kernel/portfolio/accounting.py                        |      100 |        4 |     96% |111, 186, 203, 232 |
| packages/factor-kernel/src/factor\_kernel/portfolio/accounting\_numpy.py                 |       86 |       12 |     86% |32, 34, 36, 40, 138-149 |
| packages/factor-kernel/src/factor\_kernel/portfolio/capacity.py                          |      241 |       23 |     90% |108-113, 140, 146-157, 170, 211-213, 261, 266, 292-294, 361, 367, 370, 485 |
| packages/factor-kernel/src/factor\_kernel/portfolio/common.py                            |       28 |        1 |     96% |        54 |
| packages/factor-kernel/src/factor\_kernel/portfolio/construction.py                      |      311 |       68 |     78% |27, 42, 46, 50, 58, 97, 99, 101, 106, 198, 315, 321, 344-345, 350, 357-362, 461, 564-618, 630, 691, 695 |
| packages/factor-kernel/src/factor\_kernel/portfolio/costs.py                             |       75 |        3 |     96% |46-47, 107 |
| packages/factor-kernel/src/factor\_kernel/portfolio/engine.py                            |      303 |       48 |     84% |110, 115, 121, 126, 132, 134, 136, 138, 140, 142, 144, 146, 151, 153, 155, 157, 159, 161, 163, 165, 167, 169, 171, 173, 175, 177, 179, 181, 183, 185, 187, 189, 191, 195, 197, 203, 278, 312, 317, 325, 371, 494, 541-546, 726, 759, 765 |
| packages/factor-kernel/src/factor\_kernel/portfolio/execution.py                         |       15 |        3 |     80% | 59, 68-71 |
| packages/factor-kernel/src/factor\_kernel/portfolio/execution\_adapters.py               |       91 |        6 |     93% |49, 60, 62, 67, 98, 133 |
| packages/factor-kernel/src/factor\_kernel/portfolio/execution\_cash.py                   |       82 |        2 |     98% |    23, 98 |
| packages/factor-kernel/src/factor\_kernel/portfolio/execution\_coordinator.py            |       87 |        3 |     97% |89-90, 113 |
| packages/factor-kernel/src/factor\_kernel/portfolio/execution\_fills.py                  |       66 |        0 |    100% |           |
| packages/factor-kernel/src/factor\_kernel/portfolio/execution\_preflight.py              |       37 |        1 |     97% |        32 |
| packages/factor-kernel/src/factor\_kernel/portfolio/execution\_schema.py                 |      242 |       26 |     89% |30, 32, 54, 75, 77, 79, 81, 139, 141, 189, 191, 193, 238, 240, 242, 244, 248, 252, 256, 260, 263, 265, 269, 403, 407, 424 |
| packages/factor-kernel/src/factor\_kernel/portfolio/interface.py                         |      304 |       39 |     87% |151, 156, 161, 171, 175, 177, 180, 182, 184, 187, 192, 197, 209, 214, 234, 236, 243, 247, 252, 257, 260, 263, 268, 273, 276, 279, 282, 285, 297, 328, 331, 333, 337, 344, 352, 387, 484, 492, 498 |
| packages/factor-kernel/src/factor\_kernel/portfolio/market.py                            |       78 |        7 |     91% |117, 136, 139, 142, 149, 164, 166 |
| packages/factor-kernel/src/factor\_kernel/portfolio/metrics.py                           |      125 |       10 |     92% |23, 94, 193, 221, 259, 295, 301, 304, 310, 323 |
| packages/factor-kernel/src/factor\_kernel/portfolio/numpy\_components.py                 |      219 |       11 |     95% |66, 70, 176, 184, 192, 243-245, 247, 249, 376 |
| packages/factor-kernel/src/factor\_kernel/portfolio/pit\_reference.py                    |      172 |       30 |     83% |54, 63-64, 73, 80, 85, 125-128, 143, 145, 154, 159, 174, 224, 226, 245-248, 250, 255-256, 258, 271, 301-308 |
| packages/factor-kernel/src/factor\_kernel/portfolio/reference.py                         |      248 |       16 |     94% |169, 172, 174, 177, 184, 187, 197, 213, 249, 460, 463, 465, 467, 469, 474, 615 |
| packages/factor-kernel/src/factor\_kernel/portfolio/signal.py                            |       27 |        7 |     74% |23, 25-29, 31 |
| packages/factor-kernel/src/factor\_kernel/registry/\_\_init\_\_.py                       |        8 |        1 |     88% |        13 |
| packages/factor-kernel/src/factor\_kernel/schemas.py                                     |       27 |        2 |     93% |    44, 52 |
| packages/factor-kernel/src/factor\_kernel/semantics.py                                   |       54 |        3 |     94% |48, 53, 58 |
| packages/model-bench/src/model\_bench/\_\_init\_\_.py                                    |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/artifact\_schemas/\_\_init\_\_.py                  |       23 |        2 |     91% |    40, 59 |
| packages/model-bench/src/model\_bench/cli.py                                             |      190 |       66 |     65% |17-62, 257, 288-289, 305-307, 311, 326-328, 333-359, 364-383, 388-394, 408, 422-426, 472-489, 493 |
| packages/model-bench/src/model\_bench/core/\_\_init\_\_.py                               |       33 |       14 |     58% |75-77, 83-85, 87-89, 91-93, 100-102, 104-106, 112-114 |
| packages/model-bench/src/model\_bench/core/ablation.py                                   |      417 |       49 |     88% |72, 116, 119, 128, 203, 205, 211, 216, 220, 240, 246, 249, 252, 255-260, 284-286, 341, 346, 349, 357, 363, 376, 418, 420, 422, 426, 463, 472, 478, 484, 490, 493, 498, 500, 503, 523, 651, 668-670, 675, 691-692 |
| packages/model-bench/src/model\_bench/core/ablation\_executor.py                         |      192 |       23 |     88% |31, 50, 90, 145, 149, 206, 222, 252, 256, 278-283, 295-303, 329, 345 |
| packages/model-bench/src/model\_bench/core/ablation\_runner.py                           |      232 |       38 |     84% |34, 37-43, 54, 82, 85, 99-107, 110, 203-204, 224, 288, 349, 351, 354, 369-370, 391-392, 401, 435, 438, 512-516 |
| packages/model-bench/src/model\_bench/core/ablation\_scheduler.py                        |      151 |       62 |     59% |38, 51, 57, 87-98, 103-104, 115, 134, 137-138, 141-142, 146-157, 167, 182-266 |
| packages/model-bench/src/model\_bench/core/ablation\_worker.py                           |       39 |       39 |      0% |      3-60 |
| packages/model-bench/src/model\_bench/core/artifact\_spec.py                             |       55 |        1 |     98% |        99 |
| packages/model-bench/src/model\_bench/core/config.py                                     |      107 |        3 |     97% |39, 50, 186 |
| packages/model-bench/src/model\_bench/core/config\_contract.py                           |      304 |       13 |     96% |154, 158, 160, 207, 253-254, 259, 282-283, 299, 448, 610, 619 |
| packages/model-bench/src/model\_bench/core/config\_spec.py                               |      239 |        2 |     99% |  366, 430 |
| packages/model-bench/src/model\_bench/core/context.py                                    |       90 |        9 |     90% |103-105, 141-142, 158, 168-169, 177 |
| packages/model-bench/src/model\_bench/core/execution\_reference\_config.py               |      109 |        5 |     95% |49, 62, 64, 77, 170 |
| packages/model-bench/src/model\_bench/core/paths.py                                      |       45 |        1 |     98% |        86 |
| packages/model-bench/src/model\_bench/core/project.py                                    |       29 |        3 |     90% | 50, 62-63 |
| packages/model-bench/src/model\_bench/core/stage\_spec.py                                |       66 |        4 |     94% |94-95, 99, 117 |
| packages/model-bench/src/model\_bench/core/stages.py                                     |       57 |       27 |     53% |23, 29, 50-72, 79-80, 89-96, 103-108, 112 |
| packages/model-bench/src/model\_bench/core/symbols.py                                    |        3 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/core/vendor\_codes.py                              |      147 |       17 |     88% |41, 48-49, 57, 64, 71-72, 78, 101, 110, 131, 177, 188, 191-192, 195, 207 |
| packages/model-bench/src/model\_bench/data/\_\_init\_\_.py                               |        8 |        2 |     75% |     24-26 |
| packages/model-bench/src/model\_bench/data/agent20\_expr.py                              |      291 |      170 |     42% |34, 56, 70-107, 112, 116-141, 145-159, 163-186, 190-192, 196-205, 209-229, 241, 244, 252-274, 283, 286, 295, 297, 304, 308, 314, 324, 351, 370, 375, 379-381, 385-394, 408-415, 418-421, 424-426 |
| packages/model-bench/src/model\_bench/data/agent20\_panel.py                             |      277 |       59 |     79% |42, 47, 54, 61, 63, 68, 74, 105-160, 186, 232, 238, 243, 266, 273, 305, 309-320, 357, 436-437, 441, 459, 474, 499, 518-519, 531, 542, 548, 565, 569, 576, 616-617, 625-632 |
| packages/model-bench/src/model\_bench/data/alpha150\_transformer.py                      |      127 |       15 |     88% |34, 82, 84, 86, 89, 92, 183, 185, 187, 191, 221, 223, 235, 253, 259 |
| packages/model-bench/src/model\_bench/data/alpha158\_agent20\_panel.py                   |      165 |       37 |     78% |75, 117, 124, 159, 178, 185, 214, 218, 247, 272, 281-325, 330-351, 357, 360, 366, 390-397 |
| packages/model-bench/src/model\_bench/data/clickhouse\_env.py                            |       50 |        1 |     98% |        82 |
| packages/model-bench/src/model\_bench/data/config.py                                     |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/data/connector.py                                  |       74 |        6 |     92% |90, 128-135, 142, 155 |
| packages/model-bench/src/model\_bench/data/data\_check.py                                |      309 |      164 |     47% |25-59, 82-116, 121-135, 146-148, 166-198, 220, 223-224, 232-233, 328-330, 334-339, 343-345, 349-351, 355, 358-363, 369-373, 381-383, 388-392, 475-516, 521-528, 533-535, 539 |
| packages/model-bench/src/model\_bench/data/dataset.py                                    |      253 |       55 |     78% |150-160, 178-195, 240, 254, 329, 338-344, 353-359, 381, 395, 398, 406-414, 444-445, 467-477, 479-495, 512, 528-530, 571, 579, 598-621, 626-633, 638-639, 643 |
| packages/model-bench/src/model\_bench/data/execution\_reference.py                       |      146 |        9 |     94% |122, 128, 131, 133, 168, 263, 277, 279, 326 |
| packages/model-bench/src/model\_bench/data/factor\_panel\_inputs.py                      |       90 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/data/filters.py                                    |      234 |       22 |     91% |34, 64-70, 206, 269, 284, 316-318, 321-323, 508-509, 523-524, 557, 560, 577-579, 588 |
| packages/model-bench/src/model\_bench/data/index\_membership.py                          |       20 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/data/industry.py                                   |       74 |        7 |     91% |80-83, 123-125 |
| packages/model-bench/src/model\_bench/data/instrument\_codes.py                          |       82 |       11 |     87% |46, 119, 146, 159, 163-170 |
| packages/model-bench/src/model\_bench/data/io.py                                         |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/data/labels.py                                     |      147 |       19 |     87% |34, 37, 39, 74-93, 118, 120, 124, 129, 138, 141, 144 |
| packages/model-bench/src/model\_bench/data/listing\_age.py                               |       52 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/data/market\_cap.py                                |       50 |        1 |     98% |        73 |
| packages/model-bench/src/model\_bench/data/opening\_audit.py                             |       70 |        5 |     93% |37, 46, 54, 93, 96 |
| packages/model-bench/src/model\_bench/data/post\_open\_bundle.py                         |      337 |       38 |     89% |74-76, 82, 90, 113, 119, 127, 139, 146, 155, 166, 171, 186, 284, 317, 319, 326, 328, 330, 339, 423, 436, 444, 446, 452, 459, 463, 466, 471, 476, 486, 514-516, 566, 581, 583, 589 |
| packages/model-bench/src/model\_bench/data/preprocess.py                                 |       67 |        4 |     94% |27, 52, 92, 148 |
| packages/model-bench/src/model\_bench/data/qlib\_alpha158.py                             |      120 |      109 |      9% |37-99, 120-156, 170-213, 226-250, 258-278, 283-291 |
| packages/model-bench/src/model\_bench/data/qlib\_universe.py                             |       74 |        3 |     96% |110, 120, 130 |
| packages/model-bench/src/model\_bench/data/reference.py                                  |      235 |       20 |     91% |128-137, 140, 280, 301, 328, 350, 367, 371, 374, 379, 384, 402-405, 437, 490, 558, 594, 603, 612 |
| packages/model-bench/src/model\_bench/data/reference\_tables.py                          |       51 |       12 |     76% |58-66, 78-91, 102, 113-121 |
| packages/model-bench/src/model\_bench/data/schemas.py                                    |       84 |       16 |     81% |30, 53, 58, 62, 79, 85, 87, 89, 91, 93, 95, 101, 106, 110, 115, 128 |
| packages/model-bench/src/model\_bench/data/split.py                                      |       53 |        8 |     85% |24, 38, 76, 83-85, 91, 93 |
| packages/model-bench/src/model\_bench/data/window.py                                     |      162 |       27 |     83% |26, 67, 69, 71, 75, 107, 121-122, 135, 162, 164, 166, 170, 179-180, 182, 217, 228, 233, 242, 255-257, 271, 277, 281, 284 |
| packages/model-bench/src/model\_bench/evaluation/\_\_init\_\_.py                         |        8 |        2 |     75% |     15-17 |
| packages/model-bench/src/model\_bench/evaluation/config.py                               |      156 |       14 |     91% |120, 141, 146, 156, 160, 167, 172, 178, 201, 203, 208, 210, 219, 282 |
| packages/model-bench/src/model\_bench/evaluation/eval\_check.py                          |       38 |        8 |     79% |70-84, 88-93, 97 |
| packages/model-bench/src/model\_bench/evaluation/evaluator.py                            |      111 |        4 |     96% |54, 192, 196, 241 |
| packages/model-bench/src/model\_bench/evaluation/io.py                                   |      103 |       35 |     66% |19, 27, 35, 49-80, 100-103, 136-138, 148, 155, 158-160, 170 |
| packages/model-bench/src/model\_bench/evaluation/neutralization.py                       |      211 |       15 |     93% |83-86, 111, 164, 246, 331, 343-344, 364, 379, 433, 445, 458-459 |
| packages/model-bench/src/model\_bench/evaluation/null\_baselines.py                      |       63 |       27 |     57% |55, 62-63, 65, 98, 102, 119-129, 133-149, 153-162, 166 |
| packages/model-bench/src/model\_bench/evaluation/pipeline.py                             |      176 |       21 |     88% |81, 100, 298, 308-319, 335-344, 351-352 |
| packages/model-bench/src/model\_bench/evaluation/plots.py                                |      410 |      138 |     66% |73, 105, 139, 153, 160, 171, 234, 291-340, 349-362, 379-391, 408-414, 437-441, 447, 449, 452, 458, 471, 475-477, 492, 497-500, 528-638, 651, 686, 698, 715, 758, 762 |
| packages/model-bench/src/model\_bench/evaluation/portfolio\_backtest.py                  |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/evaluation/prediction\_blend.py                    |      168 |       72 |     57% |38, 42, 46, 71-72, 92-130, 139, 165, 173, 197, 199, 202, 207, 213-217, 222, 226, 229, 231, 234, 239-248, 252-257, 261-304, 308-324, 328 |
| packages/model-bench/src/model\_bench/evaluation/report.py                               |        9 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/\_\_init\_\_.py                             |        1 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/autoformer/\_\_init\_\_.py                  |        2 |        2 |      0% |       3-5 |
| packages/model-bench/src/model\_bench/models/autoformer/wrapper.py                       |      208 |      208 |      0% |    17-422 |
| packages/model-bench/src/model\_bench/models/cross\_section\_transformer/\_\_init\_\_.py |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/cross\_section\_transformer/wrapper.py      |       60 |       12 |     80% |27-31, 60, 62, 66, 118, 123, 127, 132 |
| packages/model-bench/src/model\_bench/models/crossformer/\_\_init\_\_.py                 |        2 |        2 |      0% |       3-5 |
| packages/model-bench/src/model\_bench/models/crossformer/wrapper.py                      |       67 |       67 |      0% |     3-142 |
| packages/model-bench/src/model\_bench/models/factor\_sequence\_baseline/\_\_init\_\_.py  |        0 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/factor\_sequence\_baseline/wrapper.py       |       35 |        3 |     91% |51, 53, 55 |
| packages/model-bench/src/model\_bench/models/fedformer/\_\_init\_\_.py                   |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/fedformer/wrapper.py                        |      116 |       78 |     33% |33-40, 47-52, 56-60, 67-68, 71-73, 82, 84, 95, 117-130, 133-140, 160-193, 201-223, 228-230 |
| packages/model-bench/src/model\_bench/models/informer/\_\_init\_\_.py                    |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/informer/wrapper.py                         |      223 |      148 |     34% |42-49, 62-69, 95, 135-137, 180-192, 195-208, 220-230, 233-237, 257-274, 277-282, 299-316, 319-323, 343-368, 377-387, 403-404, 424-426, 474-534, 537-578, 593-603 |
| packages/model-bench/src/model\_bench/models/itransformer/\_\_init\_\_.py                |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/itransformer/wrapper.py                     |       49 |       11 |     78% |26-30, 52, 54, 56, 85, 87, 91 |
| packages/model-bench/src/model\_bench/models/kronos/\_\_init\_\_.py                      |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/kronos/wrapper.py                           |       93 |       75 |     19% |42-49, 54, 68-75, 80-93, 106-110, 113-117, 144-185, 193-212, 217-220 |
| packages/model-bench/src/model\_bench/models/mlp\_baseline.py                            |       29 |        2 |     93% |    25, 42 |
| packages/model-bench/src/model\_bench/models/multi\_task\_baseline/\_\_init\_\_.py       |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/multi\_task\_baseline/wrapper.py            |       54 |        8 |     85% |28-32, 62, 64, 66 |
| packages/model-bench/src/model\_bench/models/patchtst/\_\_init\_\_.py                    |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/patchtst/wrapper.py                         |       57 |        4 |     93% |62, 89, 96, 126 |
| packages/model-bench/src/model\_bench/models/timebridge/\_\_init\_\_.py                  |        2 |        0 |    100% |           |
| packages/model-bench/src/model\_bench/models/timebridge/wrapper.py                       |      236 |       11 |     95% |36, 86, 148, 190-194, 443, 447, 473 |
| packages/model-bench/src/model\_bench/models/vanilla\_transformer/\_\_init\_\_.py        |        2 |        2 |      0% |       3-5 |
| packages/model-bench/src/model\_bench/models/vanilla\_transformer/wrapper.py             |       48 |       48 |      0% |     3-109 |
| packages/model-bench/src/model\_bench/training/\_\_init\_\_.py                           |        8 |        4 |     50% |     14-18 |
| packages/model-bench/src/model\_bench/training/adapters.py                               |      187 |       55 |     71% |22, 36, 44, 56, 99, 124-135, 138-139, 150, 188, 198, 201, 212, 239, 243, 248, 252, 271, 275, 277, 282, 287, 322-333, 353-354, 363-367, 371-372, 391, 393, 440-447 |
| packages/model-bench/src/model\_bench/training/checkpoint\_audit.py                      |      357 |       39 |     89% |64, 70, 76, 80, 84, 97, 109, 135-144, 179, 204, 379, 398, 489, 689, 703, 768, 780-793, 808-809, 871, 880, 887-888, 910, 928, 935, 948 |
| packages/model-bench/src/model\_bench/training/config.py                                 |      311 |       49 |     84% |123, 146, 150-151, 156, 164, 171, 175, 181, 186, 193, 204, 207, 209, 214, 219, 275, 280, 286, 289, 294, 297, 302, 317, 330, 332, 334, 348, 359, 361, 363, 365, 369, 373, 379, 383, 389, 391, 396, 408, 418, 424, 438, 444, 448, 452, 455-457 |
| packages/model-bench/src/model\_bench/training/correlation.py                            |       55 |        6 |     89% |28, 32, 46, 59, 69, 98 |
| packages/model-bench/src/model\_bench/training/datasets.py                               |      117 |        9 |     92% |91-97, 128, 165, 189, 203 |
| packages/model-bench/src/model\_bench/training/io.py                                     |       71 |        7 |     90% |21, 47-48, 50, 57, 72, 108 |
| packages/model-bench/src/model\_bench/training/kronos\_common.py                         |       59 |       59 |      0% |     3-100 |
| packages/model-bench/src/model\_bench/training/kronos\_datasets.py                       |      119 |      119 |      0% |     3-210 |
| packages/model-bench/src/model\_bench/training/kronos\_pipeline.py                       |      308 |      308 |      0% |     3-928 |
| packages/model-bench/src/model\_bench/training/kronos\_provider.py                       |       31 |       31 |      0% |     3-102 |
| packages/model-bench/src/model\_bench/training/kronos\_trainer.py                        |      160 |      160 |      0% |     3-402 |
| packages/model-bench/src/model\_bench/training/lightgbm\_alphaloop.py                    |       66 |       13 |     80% |46, 61, 63, 89, 91, 106, 111, 148-153 |
| packages/model-bench/src/model\_bench/training/losses.py                                 |       71 |       13 |     82% |19, 33, 40, 43, 50-51, 54, 107, 109, 111, 124, 145-148 |
| packages/model-bench/src/model\_bench/training/metrics.py                                |       90 |       10 |     89% |23, 59, 76, 85-86, 89, 106, 124, 145, 153 |
| packages/model-bench/src/model\_bench/training/model\_loader.py                          |       48 |        7 |     85% |14-15, 18, 21, 47, 72-73 |
| packages/model-bench/src/model\_bench/training/optim.py                                  |       21 |        4 |     81% | 27, 37-43 |
| packages/model-bench/src/model\_bench/training/pipeline.py                               |       66 |        4 |     94% |31-33, 54, 56 |
| packages/model-bench/src/model\_bench/training/plots.py                                  |       55 |        1 |     98% |        84 |
| packages/model-bench/src/model\_bench/training/predictor.py                              |       69 |       27 |     61% |59, 91-96, 112, 118-119, 130-132, 140-143, 147-156 |
| packages/model-bench/src/model\_bench/training/refit.py                                  |       78 |        6 |     92% |37, 47, 72, 79, 94, 151 |
| packages/model-bench/src/model\_bench/training/schemas.py                                |      116 |       23 |     80% |43, 45, 53, 58, 64, 66, 68, 72, 129-130, 151, 159-160, 166, 183, 185, 188, 190, 194, 196, 201, 208, 213 |
| packages/model-bench/src/model\_bench/training/tabular\_pipeline.py                      |      382 |       56 |     85% |104-105, 109, 113, 117, 150, 159, 205-221, 232, 240, 282, 385-389, 401-405, 410, 430, 442-445, 452, 470, 472, 476, 480, 511, 517, 537, 561, 565-567, 580, 582, 584, 596, 614, 621, 624, 639, 642, 663, 687, 693, 699, 741, 786-787 |
| packages/model-bench/src/model\_bench/training/train\_check.py                           |       82 |       82 |      0% |     3-167 |
| packages/model-bench/src/model\_bench/training/trainer.py                                |      231 |       56 |     76% |145, 148-153, 212-213, 285, 340, 357-363, 383-387, 390-401, 406-410, 417, 424-426, 432-433, 444-446, 454-457, 461-470 |
| **TOTAL**                                                                                | **28205** | **5014** | **82%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/alphaend-labs/alpha-kernel/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/alphaend-labs/alpha-kernel/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/alphaend-labs/alpha-kernel/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/alphaend-labs/alpha-kernel/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Falphaend-labs%2Falpha-kernel%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/alphaend-labs/alpha-kernel/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.