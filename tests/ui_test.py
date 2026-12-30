import os
from playwright.sync_api import sync_playwright
from pathlib import Path
P=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/usr/bin/chromium'),headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
 page=b.new_page(viewport={'width':1440,'height':920},accept_downloads=True)
 errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto('http://localhost:8765/');page.wait_for_selector('h1:has-text("Which trucks should you")');assert page.locator('#overview-comparison').inner_text().find('78 of 142 repair cases')>=0; assert '1,009' in page.locator('#selected-trucks').inner_text(); page.screenshot(path='/tmp/truck-overview.png',full_page=True)
 page.locator('nav a[href="#vehicles"]').click();page.wait_for_selector('#q');page.fill('#q','1');page.select_option('#priority','4');assert page.locator('tbody tr').count()>0
 with page.expect_download() as d:page.click('#export')
 assert d.value.suggested_filename=='vehicle-selection.csv'
 page.goto('http://localhost:8765/#vehicle=1');page.wait_for_selector('#riskchart');page.locator('#truck-technical summary').click();page.select_option('#signal','20');assert page.locator('#signalstats').inner_text();page.screenshot(path='/tmp/truck-vehicle.png',full_page=True)
 page.goto('http://localhost:8765/#planning');page.wait_for_selector('#cap');page.locator('#cap').fill('30');assert page.locator('#capval').inner_text()=='30%';assert page.locator('#plancompare').inner_text().find('96 of 142 repair cases')>=0;page.screenshot(path='/tmp/truck-planning.png',full_page=True)
 page.goto('http://localhost:8765/#validation');page.wait_for_selector('h1:has-text("Does the system actually work?")');assert page.locator('.result.good').inner_text().find('77')>=0; page.locator('.detail-block summary').click(); assert page.locator('.cm').count()==2
 page.goto('http://localhost:8765/#upload');page.wait_for_selector('#sample');page.click('#sample');page.wait_for_selector('#result-export');assert page.locator('#upload-results tbody tr').count()==2
 page.set_input_files('#readouts',P/'samples/operational_readouts.csv');page.set_input_files('#specs',P/'samples/specifications.csv');page.click('#run');page.wait_for_function("document.querySelector('#upload-status').innerText.startsWith('Finished')");page.locator('#upload-results tbody a').first.click();page.wait_for_selector('#riskchart');page.locator('#truck-technical summary').click();page.wait_for_selector('#signalchart')
 page.goto('http://localhost:8765/#method');page.wait_for_selector('h1:has-text("How the system works")')
 mobile=b.new_page(viewport={'width':390,'height':844},is_mobile=True,device_scale_factor=1,has_touch=True);mobile.on('pageerror',lambda e:errors.append(str(e)));mobile.goto('http://localhost:8765/');mobile.wait_for_selector('h1:has-text("Which trucks should you")');mobile.screenshot(path='/tmp/truck-mobile.png',full_page=True);assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth")
 mobile.click('#menu');mobile.locator('nav a[href="#vehicles"]').click();mobile.wait_for_selector('#q');assert mobile.evaluate("document.documentElement.scrollWidth <= innerWidth")
 print('UI checks passed; page errors:',errors)
 assert not errors
 b.close()
