"""Replay the auxiliary complete three-term classification of two CS copies."""

from argparse import ArgumentParser
from pathlib import Path
import json

from verify import Replay,guard,load


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    args=p.parse_args()
    run=Replay(args.work,'c++')
    prev=run.problem.parent/'cs3-five'
    computed=prev/'out/double_classes.json'
    computed.parent.mkdir(exist_ok=True)
    run.py(prev/'code/copy_product/double_classes.py')
    result=load(computed)
    archived=load(prev/'acceptance/reports/double_classes.json')
    for field in archived:
        if field!='seconds':guard(archived[field]==result[field],'two-CS classification '+field)
    guard(result['four_qubit_stabilizer_rays']==36720 and result['two_copy_three_term_decompositions']==16 and
          result['participating_rays']==result['participating_product_rays']==48,'complete two-CS dictionary')
    proof={'complete_four_qubit_dictionary':36720,'number_of_three_term_supports':16,
           'participants':48,'product_participants':48,'all_non_timing_reference_fields_match':True}
    (run.work/'cs2-receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof,sort_keys=True))


if __name__=='__main__':
    main()
