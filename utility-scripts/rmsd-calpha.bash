if [ $# -ne 2 ] ; then
    echo "Usage: $0 reference_directory mobile_directory"
    exit 0
fi


REF_DIR=$1
MOB_DIR=$2



for mob in $(ls $MOB_DIR | grep '\.pdb$') ; do

  pdb=$(basename $mob)
  ref=$REF_DIR/$pdb
  mob=$MOB_DIR/$mob

  if ! [ -f $ref ] ; then
    echo missing $ref > /dev/stderr
    exit 1
  fi

  id=$(basename $pdb)
  id=${id%.pdb}
  echo $id chains M P

  profit << EOF | grep RMS:
    ref $ref
    mob $mob
    atom CA
    zone M3-M179:M3-M179
    fit
    rzone P1-P9:P1-P9
    quit
EOF
done

