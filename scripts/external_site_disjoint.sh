#!/bin/bash
# External tests restricted to test sites whose institution has no sessions in the TRAINING data actually used
# (under-18, after QC), so the test is site-disjoint. Institutions are matched across releases by name
# (Leuven = KUL, Trinity = TCD). Training sites present:
#   ABIDE I (I->II):  CALTECH KKI LEUVEN MAX_MUN NYU OLIN PITT SDSU STANFORD TRINITY UCLA UM USM YALE (no OHSU)
#   ABIDE II (II->I): BNI EMC ETHZ GU IU KKI KUL NYU OHSU ONRC SDSU TCD UCD UCLA USM
#     (ABIDE II IP, OILH = Olin, SU = Stanford, UCLA_Long, UPSM_Long = Pitt have no sessions in our data)
# Same runs and fusions as the full external tests (0=S200 1=S400 2=DiFuMo 3=re-centred 4=MIL attention).
cd ~/abide-rsfmri-asd; A=~/miniconda3/envs/adni3val/bin/python; O=over18_asd_vs_tdc
NEW_II='II-(BNI|EMC|ETHZ|GU|IU|ONRC|UCD|OHSU)_.*'
SHARED_II='II-(KKI|NYU|SDSU|UCLA|USM|KUL|TCD)_.*'
NEW_I='CALTECH|MAX_MUN|OLIN|PITT|STANFORD|UM_1|UM_2|YALE'
SHARED_I='KKI|NYU|SDSU|UCLA_1|UCLA_2|USM|LEUVEN_1|LEUVEN_2|TRINITY'
runs() {  # $1 = ext-ABIDE-II or ext-ABIDE-I
  echo "*$1_schaefer200tian32_${O}_tangent-confounds_logreg_bp_u18" "*$1_schaefer400tian32_${O}_tangent-confounds_logreg_bp_u18atl" \
       "*$1_difumo256_${O}_tangent-confounds_logreg_bp_u18atl" "*$1_schaefer200tian32_${O}_rtangent-confounds_logreg_bp_u18rt" \
       "*$1_schaefer200tian32_${O}_wbag_milattn_bp_u18milattn"
}
case_() {  # $1 = run tag, $2 = label, $3 = which sites, $4 = site regex
  echo "### external $2, $3 sites only"
  $A scripts/compare_auc.py $(runs $1) --fuse 0+1+2+3 0+1+2+3+4 --sites "$4" 2>&1
}
case_ ext-ABIDE-II "I->II" new "$NEW_II"
case_ ext-ABIDE-II "I->II" shared "$SHARED_II"
case_ ext-ABIDE-I "II->I" new "$NEW_I"
case_ ext-ABIDE-I "II->I" shared "$SHARED_I"
