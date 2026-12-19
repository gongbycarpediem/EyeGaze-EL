"""Repeat goal_aug.py unchanged apart from initialization seeds."""
import goal_geometry
import runpy,sys
goal_geometry.SEEDS=(6801,6802,6803) if '--third' in sys.argv else (6701,6702,6703)
runpy.run_module('goal_aug',run_name='__main__')
